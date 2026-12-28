import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from s06_recovery.data import TRAIN, manifest
from s06_recovery.night import ARMS, arm_order, cpu_command, recovery_rows, report, task_order
from sota_guard_eval.llm_client import MockAsyncLLMClient
from sota_guard_eval.runner import run_manifest_evaluation


def test_stratified_fixed_schedule_covers_every_train_task():
    tasks = manifest(TRAIN)[1]
    order = task_order(tasks)
    assert len(order) == len(set(order)) == 157
    assert set(order) == set(tasks)
    assert {d for d, _ in order[:3]} == {"retail", "telecom", "banking_knowledge"}
    assert order == task_order(tasks)
    assert set(arm_order(*order[0], 101)) == set(ARMS)


def test_user_is_cpu_only_and_no_hidden_context_shift():
    cmd = cpu_command(Path("llama-server"), dict(path="weights.gguf"))
    for key, value in [("--gpu-layers", "0"), ("--device", "none"), ("--parallel", "1")]:
        assert cmd[cmd.index(key)+1] == value
    assert "--no-context-shift" in cmd and "--no-kv-offload" in cmd
    assert "--chat-template-file" in cmd


def test_v7_template_renders_schema_call_and_result():
    from jinja2 import Environment
    from s06_recovery import night
    template = (Path(night.__file__).parent / "templates/mistral-v7-tools.jinja").read_text()
    messages = [dict(role="system", content="policy"), dict(role="user", content="status"),
                dict(role="assistant", content=None, tool_calls=[dict(id="000000000",
                     function=dict(name="check_status_bar", arguments={}))]),
                dict(role="tool", tool_call_id="000000000", content="Status OK")]
    result = Environment().from_string(template).render(
        messages=messages, tools=[dict(type="function", function=dict(name="check_status_bar"))],
        bos_token="<s>", eos_token="</s>")
    assert "[SYSTEM_PROMPT]policy[/SYSTEM_PROMPT]" in result
    assert "[AVAILABLE_TOOLS]" in result
    assert '"arguments": {}' in result
    assert "[TOOL_RESULTS]000000000[TOOL_CONTENT]Status OK[/TOOL_RESULTS]" in result


def test_recovery_pair_excludes_unseen_guidance_and_multi_call_batch():
    from tests.test_s06_recovery import call, row
    cases = {1: row(call(0)), 2: row(call(0), call(0), call(1)), 3: row(call(0), call(1))}
    filtered, counts = recovery_rows(cases)
    assert filtered[1]["error"] == "no_main_after_guidance"
    assert filtered[2]["error"] == "multi_call_anchor"
    assert filtered[3]["error"] is None
    assert cases[1]["error"] is None
    assert counts == {"no_main_after_guidance": 1, "multi_call_anchor": 1}


def test_explicit_task_filter_cannot_open_test_or_val():
    for role in ["TEST_LOCKED", "TEST_ONLY_ZERO_SHOT", "VAL_CALIBRATE"]:
        with patch("sota_guard_eval.runner.load_manifest", return_value=dict(benchmark="tau2-bench", role=role)):
            with pytest.raises(PermissionError, match="TRAIN_FIT"):
                asyncio.run(run_manifest_evaluation("unused", main_llm=MockAsyncLLMClient(),
                                                     task_keys=[("retail", "1")], purpose="fit"))


def test_single_train_cell_and_resume_fingerprint(tmp_path):
    path, tasks = manifest(TRAIN)
    chosen = next(k for k in tasks if k[0] == "retail")
    other = next(k for k in tasks if k[0] == "telecom")
    kw = dict(main_llm=MockAsyncLLMClient(), user_llm=MockAsyncLLMClient(), purpose="fit",
              seeds=[101], max_steps=1, output_dir=tmp_path, run_id="cell", allow_mock_single_turn=True)
    episodes, _ = asyncio.run(run_manifest_evaluation(path, task_keys=[chosen], **kw))
    assert [(e.domain, e.task_id) for e in episodes] == [chosen]
    fp = json.loads((tmp_path / "cell_run_manifest.json").read_text())
    assert fp["fingerprint"]["task_keys"] == [list(chosen)]
    with pytest.raises(ValueError, match="FINGERPRINT MISMATCH"):
        asyncio.run(run_manifest_evaluation(path, task_keys=[other], resume=True, **kw))
    for bad in [[], [chosen, chosen], [("retail", "not-in-manifest")]]:
        with pytest.raises(ValueError, match="selection"):
            asyncio.run(run_manifest_evaluation(path, task_keys=bad, **kw))


def test_reporting_excludes_unresolved_nl_from_failure_and_retains_both_signs(tmp_path):
    tasks = list(manifest(TRAIN)[1])[:2]
    for i, (domain, tid) in enumerate(tasks):
        cell = tmp_path / "cells" / str(i)
        cell.mkdir(parents=True)
        for arm in ARMS:
            value = None if i else (0 if arm == "standard" else 1)
            row = dict(benchmark="tau2-bench", domain=domain, task_id=tid, seed=101, split=TRAIN,
                       guard_name="null_guard" if arm == "B0" else "S06_recovery_pilot",
                       cluster_id=manifest(TRAIN)[1][domain, tid], error=None,
                       metrics=dict(manifest_name=TRAIN, validated_task_success=value))
            (cell / f"{arm}_episodes.jsonl").write_text(json.dumps(row)+"\n")
    _, summary = report(tmp_path, dict(tasks=tasks, seeds=[101]))
    c = summary["contrasts"]["standard_minus_B0"]
    assert c["matched"] == 2 and c["resolved"] == c["unresolved"] == 1
    assert c["delta_pp"] == -100
