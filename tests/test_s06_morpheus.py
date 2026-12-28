import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from s06_recovery.collect import CollectionConfig, collect
from s06_recovery.morpheus import server_command, specs
from s06_recovery.transport import MistralCompatClient, mistral_messages


def test_mistral_ids_preserve_history_and_are_stable_across_random_uuids():
    def messages(uid):
        return [dict(role="assistant", content="", tool_calls=[dict(
            id=uid, type="function", function=dict(name="read", arguments='{}'))]),
            dict(role="tool", tool_call_id=uid, content='{"status":"pending"}')]
    a = messages("user_tool:long-random-uuid-a")
    before = deepcopy(a)
    b = messages("user_tool:long-random-uuid-b")
    assert mistral_messages(a) == mistral_messages(b)
    assert a == before
    result = mistral_messages(a)
    assert result[0]["tool_calls"][0]["id"] == result[1]["tool_call_id"] == "000000000"
    assert result[0]["content"] == ""  # Never invent assistant text.
    with pytest.raises(ValueError, match="preceding"):
        mistral_messages(a[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        mistral_messages([a[0], a[0]])


def test_two_gpu_reservations_and_bounded_contexts():
    configs = list(specs())
    assert [s[2] for s in configs] == [0, 1, 0]
    assert sum(s[4] for s in configs if s[2] == 0) <= .95
    assert configs[0][5] >= 32768
    main_cmd = server_command(configs[0])
    assert main_cmd[main_cmd.index("--cpu-offload-gb") + 1] == "1"
    for spec in configs:
        cmd = server_command(spec)
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
        assert cmd[cmd.index("--max-num-seqs") + 1] == "1"
        assert cmd[cmd.index("--revision") + 1] == spec[1]
        assert "--enforce-eager" in cmd


def test_pilot_configuration_and_resume_barrier(tmp_path):
    seen = []
    async def runner(path, **kw):
        user = kw["user_llm"]
        assert isinstance(user, MistralCompatClient)
        assert user.model_name == "other-mistral"
        assert kw["main_llm"].config.extra_body["chat_template_kwargs"]["enable_thinking"] is False
        assert kw["resume"] is False
        seen.append(kw["run_id"])
        return [SimpleNamespace(error=None, metrics={})], {}
    config = CollectionConfig(user_model="other-mistral", taint_device="cpu",
                              taint_dtype="float32", disable_thinking=True, mistral_ids=True)
    out = tmp_path / "run"
    with patch("sota_guard_eval.runner.run_manifest_evaluation", side_effect=runner):
        asyncio.run(collect(out, 2, [101], [8000, 8002, 8016], config=config, strict=True))
    assert len(seen) == 4
    with pytest.raises(ValueError, match="design mismatch"):
        asyncio.run(collect(out, 3, [101], [8000, 8002, 8016], config=config, resume=True))


def test_collector_rejects_failed_episode_before_next_arm(tmp_path):
    async def runner(path, **kw):
        return [SimpleNamespace(error="OOM", metrics={"infra_error": True})], {}
    with patch("sota_guard_eval.runner.run_manifest_evaluation", side_effect=runner) as stub:
        with pytest.raises(RuntimeError, match="Invalid collection"):
            asyncio.run(collect(tmp_path / "failed", 2, [101], [8000, 8002, 8016], strict=True))
        assert stub.call_count == 1
