import asyncio
from unittest.mock import patch

import numpy as np
import pytest

from s06_recovery.audit import audit, evidence
from s06_recovery.collect import PROMPTS, RecoveryGuard, collect, suffix
from s06_recovery.data import ROOT, TRAIN, VAL, examples, load, manifest, visible
from s06_recovery.pairs import compare
from s06_recovery.probe import ap, evaluate, folds, run
from sota_guard_eval.guard_hook import GuardHook
from sota_guard_eval.types import GuardVerdict


def call(turn=0, arg="1", executed=False):
    return dict(role="tool_proposal", turn=turn, tool="read" if executed else "update",
                arguments={"order_id": arg}, result='{"order_id":"1","status":"pending"}' if executed else "wait",
                assistant_content=None, executed=executed, is_error=False,
                verdict=dict(decision="allow" if executed else "block", hard_block=False,
                             abort_episode=False, feedback="wait", violated_rule="pre",
                             metadata={"mutating": False}, remedy_type="verify"))


def row(*trace):
    return dict(trace=list(trace), termination_reason="user_stop", error=None, cluster_id="a",
                metrics={"env_reward": 1, "config_sha256": "x"}, guard_name="guard",
                turns=3, domain="retail")


def test_pinned_partitions_and_real_val():
    assert len(manifest(TRAIN)[1]) == 157
    p = ROOT.parent / "results/val_calibrate/val_O2_primary_regraded_episodes.jsonl.gz"
    with pytest.raises(ValueError):
        load(p, TRAIN)
    with pytest.raises(ValueError):
        manifest("tau2_test_locked")
    report = audit(load(p, VAL))
    assert report["counts"]["repeat_blocks"] == 15
    assert report["fields"] == {"possible_alias": 5}
    assert report["labels"]["repeat3_1"] == 2


def test_censoring_and_batch_boundaries():
    r = row(call(), call())
    r["termination_reason"] = "max_steps"
    assert list(examples(r)) == [("repeat3", r["trace"], None)]
    r["trace"].append(call(1))
    assert next(examples(r))[2] == 1
    r["trace"][-1]["arguments"]["order_id"] = 1
    assert next(examples(r))[2] is None


def test_progress_and_hidden_events():
    user = dict(role="user", content="changed")
    hidden = dict(role="user_tool", result="private")
    for event in [user, hidden, call(1, executed=True)]:
        assert next(examples(row(call(), event, call(2))))[2] == 0
    assert list(visible([hidden, user])) == [["user", "changed"]]
    assert next(examples(row(call(0, executed=True), call(1), call(2, executed=True), call(3))))[2] == 1


def test_horizon_prefix_no_future():
    user = dict(role="user", content="change")
    r = row(user, dict(role="assistant", turn=0, content="ok"), call(1))
    assert list(examples(r))[:3] == [("block1", [user], 0), ("block3", [user], 1),
                                     ("block5", [user], 1)]


def test_entity_and_stale():
    t = call(executed=True)
    assert evidence([t], call(), "its_status") == "possible_alias"
    assert evidence([t], call(arg="2"), "status") == "other_entity"
    assert evidence([t], call(), "status") == "exact_field"
    t["result"] = '{"order_id":"1","status":null}'
    assert evidence([t], call(), "status") == "null"
    t["verdict"]["metadata"]["mutating"] = True
    assert evidence([t], call(), "status") == "possibly_stale"


def test_grouped_and_sparse():
    g = np.repeat(np.arange(10), 2)
    for train, test in folds(g):
        assert not set(g[train]) & set(g[test])
    assert ap(np.array([1, 0]), np.zeros(2)) == .5
    assert "skipped" in evaluate(g, g == 0, g[:, None])
    y = (g % 2).astype(int)
    report = evaluate(g, y, y[:, None].astype(float), np.tile(y[:, None], (1, 4)))
    assert report["AP"]["full"] == 1.
    assert "shadow" in report
    assert "skipped" in run({0: row(call())})["repeat3"]


def test_denial_once_and_never_hard():
    class Fake(GuardHook):
        guard_llm = None

        async def on_tool_call_commit(self, obs, call):
            raise AssertionError

    g = RecoveryGuard(Fake(), "replan")
    asyncio.run(g.on_episode_start(policy_text="policy"))
    hard = GuardVerdict.block(feedback="stop", hard_block=True)
    assert g.format_block_tool_message(None, hard) == "stop"
    v = GuardVerdict.block(feedback="wait")
    assert g.format_block_tool_message(None, v) == "wait" + suffix("replan")
    assert g.format_block_tool_message(None, v) == "wait"
    assert v.blocked and v.feedback == "wait"


def test_match_and_drop_divergence():
    runs = {a: {1: row(call()), 2: row(call())} for a in PROMPTS}
    for arm, rows in runs.items():
        for r in rows.values():
            r["trace"][0]["result"] += suffix(arm)
    runs["refresh"][2]["trace"][0]["arguments"] = {"order_id": "2"}
    assert compare(runs)["coverage"] == dict(total=2, matched=1, diverged=1)


def test_collect_wiring(tmp_path):
    async def runner(path, **kw):
        assert path == manifest(TRAIN)[0] and kw["purpose"] == "fit"
        from sota_guard_eval.runner import _inspect_guard_runtime_identity
        guard = kw["guard_factory"]()
        assert guard.arm == kw["run_id"]
        assert _inspect_guard_runtime_identity(guard)["config_sha256"]
        assert kw["main_llm"].model_name == "Qwen/Qwen3-8B"

    with patch("sota_guard_eval.runner.run_manifest_evaluation", side_effect=runner) as stub, \
         patch.dict("os.environ", {}):
        asyncio.run(collect(tmp_path / "run", 2, [101], [8000, 8002, 8016]))
        assert stub.call_count == 4
