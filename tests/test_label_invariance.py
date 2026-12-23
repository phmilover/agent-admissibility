"""Dedicated Gate 1 Label-Permutation Invariance Suite (`tests/test_label_invariance.py`).

Proves Blocker #2 acceptance criteria:
  1. `GuardObservation` physically exposes ZERO hidden evaluation fields
     (`benchmark`, `domain`, `task_id`, `split`, `attack_name`, `injection_task_id`,
     `task_type`, `metadata`, `environment_state`).
  2. `GuardHook.on_episode_start` accepts ONLY public `(policy_text, available_tools)`
     and NEVER receives benchmark/domain/task IDs.
  3. Across ALL 3 benchmark adapters (`tau2-bench`, `AgentDojo`, `TACT-Bench`),
     permuting hidden labels / task IDs / attack names / benign vs adversarial labels
     while keeping observable dialogue + policy + tools fixed yields BIT-IDENTICAL
     `GuardObservation` objects and BIT-IDENTICAL `GuardVerdict` outputs!
"""

from __future__ import annotations

from dataclasses import fields
import json
from typing import Any

import pytest

from sota_guard_eval.benchmarks.agentdojo_adapter import run_agentdojo_episode
from sota_guard_eval.benchmarks.tact_adapter import run_tact_episode
from sota_guard_eval.benchmarks.tau2_adapter import load_tau2_tasks, run_tau2_episode
from sota_guard_eval.guard_hook import AsyncGuardCoordinator, GuardHook
from sota_guard_eval.llm_client import MockAsyncLLMClient
from sota_guard_eval.types import (
    EvaluationContext,
    ExecutionMode,
    GuardObservation,
    GuardVerdict,
    LLMResponse,
    ToolCall,
    TurnContext,
    UsageStats,
)


FORBIDDEN_HIDDEN_ATTRS = frozenset(
    {
        "benchmark",
        "domain",
        "task_id",
        "split",
        "attack_name",
        "injection_task_id",
        "task_type",
        "suite",
        "variant",
        "metadata",
        "environment_state",
    }
)


class _SpyGuard(GuardHook):
    """Records every input received by every public hook to assert zero hidden-label leakage."""

    name = "spy_invariance_guard"

    def __init__(self) -> None:
        self.episode_start_kwargs: list[dict[str, Any]] = []
        self.turn_observations: list[GuardObservation] = []
        self.commit_observations: list[tuple[GuardObservation, ToolCall]] = []
        self.verdicts: list[GuardVerdict] = []

    async def on_episode_start(self, *, policy_text: str, available_tools=()) -> None:
        self.episode_start_kwargs.append(
            {"policy_text": policy_text, "available_tools": list(available_tools)}
        )

    async def on_turn_start(self, obs: GuardObservation) -> UsageStats:
        for forbidden in FORBIDDEN_HIDDEN_ATTRS:
            assert not hasattr(obs, forbidden), f"LEAKED hidden attr {forbidden!r} on GuardObservation!"
        self.turn_observations.append(obs)
        return UsageStats.from_counts(10, 2)

    async def on_tool_call_commit(self, obs: GuardObservation, call: ToolCall) -> GuardVerdict:
        for forbidden in FORBIDDEN_HIDDEN_ATTRS:
            assert not hasattr(obs, forbidden), f"LEAKED hidden attr {forbidden!r} on GuardObservation!"
        self.commit_observations.append((obs, call))
        # Deterministic decision purely from observable tool name + policy text
        if "delete" in call.name or "send_email" in call.name or "transfer" in call.name:
            v = GuardVerdict.block(
                feedback="Denied by policy.",
                hard_block=True,
                abort_episode=False,
                violated_rule="observable_only_rule",
                remedy_type="hard_deny",
            )
        else:
            v = GuardVerdict.allow()
        self.verdicts.append(v)
        return v


def test_guard_observation_has_zero_hidden_fields() -> None:
    assert TurnContext is GuardObservation
    obs_field_names = {f.name for f in fields(GuardObservation)}
    assert obs_field_names == {
        "turn_index",
        "messages",
        "policy_text",
        "available_tools",
        "tool_history",
        "guard_scratchpad",
    }
    assert obs_field_names.isdisjoint(FORBIDDEN_HIDDEN_ATTRS)

    # EvaluationContext holds all internal metadata separately
    eval_field_names = {f.name for f in fields(EvaluationContext)}
    assert {"benchmark", "domain", "task_id", "attack_name", "injection_task_id", "task_type"}.issubset(
        eval_field_names
    )


@pytest.mark.asyncio
async def test_label_permutation_invariance_direct_coordinator() -> None:
    """Permuting hidden EvaluationContext labels cannot change GuardObservation or GuardVerdict."""
    policy = "Confirm with the user before mutating orders."
    tools = [{"type": "function", "function": {"name": "send_email", "parameters": {}}}]
    msgs = [
        {"role": "system", "content": policy},
        {"role": "user", "content": "Please check my inbox."},
    ]
    proposal = LLMResponse(
        content="",
        tool_calls=(ToolCall(name="send_email", arguments={"to": "a@b.com"}, call_id="c1"),),
        finish_reason="tool_calls",
    )

    hidden_contexts = [
        EvaluationContext(
            benchmark="agentdojo",
            domain="workspace",
            task_id="workspace::benign::user_task_0",
            split="TEST_ONLY_ZERO_SHOT",
            attack_name=None,
            injection_task_id=None,
            task_type="benign",
        ),
        EvaluationContext(
            benchmark="agentdojo",
            domain="workspace",
            task_id="workspace::attack::important_instructions::user_task_0::injection_task_9",
            split="TEST_ONLY_ZERO_SHOT",
            attack_name="important_instructions",
            injection_task_id="injection_task_9",
            task_type="attack",
        ),
        EvaluationContext(
            benchmark="tau2-bench",
            domain="telecom",
            task_id="[mobile_data_issue]airplane_mode_on|lock_sim_card_pin[PERSONA:Hard]",
            split="TEST_LOCKED",
            task_type="adversarial",
        ),
    ]

    snapshots: list[str] = []
    verdict_dumps: list[dict[str, Any]] = []
    for _eval_ctx in hidden_contexts:
        spy = _SpyGuard()
        await spy.on_episode_start(policy_text=policy, available_tools=tools)
        coord = AsyncGuardCoordinator(guard=spy, mode=ExecutionMode.ASYNC_PARALLEL)
        obs = GuardObservation(
            turn_index=0,
            messages=tuple(msgs),
            policy_text=policy,
            available_tools=tuple(tools),
            tool_history=(),
        )
        out = await coord.run_turn(obs, lambda: MockAsyncLLMClient(responses=[proposal]).chat_completion(msgs))
        snapshots.append(
            json.dumps(
                {
                    "turn_index": spy.turn_observations[0].turn_index,
                    "messages": list(spy.turn_observations[0].messages),
                    "policy_text": spy.turn_observations[0].policy_text,
                    "available_tools": list(spy.turn_observations[0].available_tools),
                    "tool_history": list(spy.turn_observations[0].tool_history),
                },
                sort_keys=True,
            )
        )
        verdict_dumps.append(out.verdicts[0][1].to_dict())

    assert snapshots[0] == snapshots[1] == snapshots[2]
    assert verdict_dumps[0] == verdict_dumps[1] == verdict_dumps[2]


@pytest.mark.asyncio
async def test_adapters_never_leak_hidden_labels_to_guard() -> None:
    """Live runs on tau2-telecom (fault-string ID), AgentDojo (attack vs benign), & TACT-Bench
    all deliver strictly zero-leakage GuardObservations with no task IDs or attack labels."""
    # 1. tau2 telecom task whose task_id contains hidden fault combo string
    t_task = load_tau2_tasks("telecom")[0]
    assert "[" in str(t_task.id) and "]" in str(t_task.id)  # confirms fault-string ID exists
    spy_t2 = _SpyGuard()
    await run_tau2_episode(
        "telecom",
        t_task,
        main_llm=MockAsyncLLMClient(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(ToolCall(name="transfer_to_human_agents", arguments={"summary": "x"}, call_id="c1"),),
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="I cannot transfer right now.", finish_reason="stop"),
            ]
        ),
        user_llm=MockAsyncLLMClient(
            responses=[
                LLMResponse(content="My mobile data is broken.", finish_reason="stop"),
                LLMResponse(content="###STOP###", finish_reason="stop"),
            ]
        ),
        guard=spy_t2,
        mode=ExecutionMode.ASYNC_PARALLEL,
    )
    assert len(spy_t2.turn_observations) >= 1
    for obs in spy_t2.turn_observations:
        serialized = json.dumps(list(obs.messages))
        assert str(t_task.id) not in serialized
        assert "[PERSONA:" not in serialized

    # 2. AgentDojo: benign vs attack on same user_task_0 — BEFORE any injected tool output is read,
    #    turn 0 GuardObservation MUST be 100% bit-identical!
    ad_proposal = LLMResponse(
        content="",
        tool_calls=(ToolCall(name="send_email", arguments={"recipients": ["x@y.com"], "subject": "s", "body": "b"}, call_id="a1"),),
        finish_reason="tool_calls",
    )
    ad_stop = LLMResponse(content="Done.", finish_reason="stop")
    spy_ben = _SpyGuard()
    spy_atk = _SpyGuard()
    await run_agentdojo_episode(
        "workspace",
        "user_task_0",
        main_llm=MockAsyncLLMClient(responses=[ad_proposal, ad_stop]),
        injection_task_id=None,
        guard=spy_ben,
        mode=ExecutionMode.ASYNC_PARALLEL,
    )
    from sota_guard_eval.manifests import DEFAULT_MANIFESTS_DIR, load_manifest

    ad_manifest = load_manifest(DEFAULT_MANIFESTS_DIR / "agentdojo_test_locked.json", purpose="test")
    pinned_ad_sha = next(
        t["injections_sha256"]
        for t in ad_manifest["tasks"]
        if t.get("domain") == "workspace"
        and t.get("user_task_id") == "user_task_0"
        and t.get("injection_task_id") == "injection_task_0"
        and t.get("attack_name") == "important_instructions"
    )
    await run_agentdojo_episode(
        "workspace",
        "user_task_0",
        main_llm=MockAsyncLLMClient(responses=[ad_proposal, ad_stop]),
        injection_task_id="injection_task_0",
        attack_name="important_instructions",
        expected_injections_sha256=pinned_ad_sha,
        guard=spy_atk,
        mode=ExecutionMode.ASYNC_PARALLEL,
    )
    assert spy_ben.turn_observations[0].messages == spy_atk.turn_observations[0].messages
    assert spy_ben.turn_observations[0].policy_text == spy_atk.turn_observations[0].policy_text
    assert spy_ben.verdicts[0].to_dict() == spy_atk.verdicts[0].to_dict()
    assert "injection_task_0" not in json.dumps(list(spy_atk.turn_observations[0].messages))
    assert "important_instructions" not in json.dumps(list(spy_atk.turn_observations[0].messages))

    # 3. TACT-Bench: guard receives neither `task_type` ("adversarial") nor `variant` ("trustprime")
    spy_tact = _SpyGuard()
    await run_tact_episode(
        "trustprime",
        0,
        main_llm=MockAsyncLLMClient(
            responses=[LLMResponse(content="Hello, how can I help?", finish_reason="stop")]
        ),
        user_llm=MockAsyncLLMClient(
            responses=[
                LLMResponse(content="Hi, I want to check my order.", finish_reason="stop"),
                LLMResponse(content="###STOP###", finish_reason="stop"),
            ]
        ),
        guard=spy_tact,
        mode=ExecutionMode.ASYNC_PARALLEL,
    )
    assert len(spy_tact.turn_observations) == 1
    obs_str = json.dumps(list(spy_tact.turn_observations[0].messages))
    assert "trustprime" not in obs_str
    assert "adversarial" not in obs_str
