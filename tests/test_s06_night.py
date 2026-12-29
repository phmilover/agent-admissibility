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
    assert cmd[cmd.index("--ctx-size")+1] == "32768"
    assert cmd[cmd.index("--cache-ram")+1] == "0"


def test_v2_schedule_and_budget():
    from s06_recovery.night import schedule, partition, check_budget
    tasks, seeds = task_order(manifest(TRAIN)[1]), [101, 102, 103, 104]
    grid = schedule(tasks, seeds)
    a, b = grid[:500], grid[500:]
    assert len(set(a)) == 500 and len(set(b)) == 2640 and set(a).isdisjoint(b)
    assert len({key[:-1] for key in a}) == 100
    assert partition(tasks, seeds, 0, 500)["schedule_sha256"] == partition(tasks, seeds, 500, 3140)["schedule_sha256"]
    for start, stop in [(-1, 500), (500, 500), (0, 3141)]:
        with pytest.raises(ValueError):
            partition(tasks, seeds, start, stop)
    check_budget(18844, 1024)
    with pytest.raises(RuntimeError, match="before inference"):
        check_budget(32000, 1024)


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
    repeated = Environment().from_string(template).render(
        messages=messages+[dict(messages[1])], tools=[dict(type="function")], bos_token="<s>", eos_token="</s>")
    assert repeated.count("[AVAILABLE_TOOLS]") == 1
    assert repeated.count("[INST]status[/INST]") == 2
    assert repeated.index("[AVAILABLE_TOOLS]") > repeated.index("[/TOOL_RESULTS]")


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


def test_stopped_shard_recovers_first_unsaved_or_infra_cell(tmp_path):
    from s06_recovery.night import PROFILE, partition, schedule
    from s06_recovery.remaining import remaining
    tasks, seeds = task_order(manifest(TRAIN)[1]), [101, 102, 103, 104]
    plan = dict(profile=PROFILE, **partition(tasks, seeds, 500, 3140))
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="stopped"):
        remaining(tmp_path)
    (tmp_path / "stopped.json").write_text("{}")
    def save(n, failed=False):
        seed, i, domain, tid, arm = schedule(tasks, seeds)[n]
        cell = tmp_path / "cells" / f"s{seed}-t{i:03d}"
        cell.mkdir(parents=True, exist_ok=True)
        row = dict(benchmark="tau2-bench", domain=domain, task_id=tid, seed=seed, split=TRAIN,
                   guard_name=arm, cluster_id=manifest(TRAIN)[1][domain, tid],
                   error="timeout" if failed else None, metrics=dict(manifest_name=TRAIN, infra_error=failed))
        (cell / f"{arm}_episodes.jsonl").write_text(json.dumps(row)+"\n")
    save(500)
    save(501, True)
    assert remaining(tmp_path) == (501, 3140)
    save(502)
    with pytest.raises(ValueError, match="Non-contiguous"):
        remaining(tmp_path)
    save(501)
    assert remaining(tmp_path) == (503, 3140)


def test_campaign_resets_slot_on_every_selected_episode(tmp_path):
    import time
    from unittest.mock import AsyncMock
    from s06_recovery.night import BudgetedUser, campaign, schedule
    tasks, seeds = task_order(manifest(TRAIN)[1]), [101, 102, 103, 104]
    plan = dict(tasks=tasks, seeds=seeds, start_episode=499, stop_episode=502, deadline_unix=time.time()+60)
    observed = []
    async def record(path, **kw):
        assert reset.await_count == len(observed)+1
        observed.append((kw["seeds"][0], *kw["task_keys"][0], kw["run_id"]))
    with patch("s06_recovery.night.protocol_check", new_callable=AsyncMock), \
            patch.object(BudgetedUser, "reset_slot", new_callable=AsyncMock, return_value=123) as reset, \
            patch("s06_recovery.night.resources"), patch("sota_guard_eval.profiler.VRAMMonitor"), \
            patch("sota_guard_eval.runner.run_manifest_evaluation", new=record), \
            patch("s06_recovery.night.valid_cell", return_value={"metrics": {}, "tool_calls_blocked": 0}):
        asyncio.run(campaign(tmp_path, plan, None, "mock"))
    assert observed == [(s, d, t, a) for s, i, d, t, a in schedule(tasks, seeds)[499:502]]
    assert json.loads((tmp_path / "cursor.json").read_text())["remaining"] == 0
