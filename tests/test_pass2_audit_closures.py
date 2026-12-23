"""Pass-2 audit closure regression tests covering #14-#17, #19, #24."""

from __future__ import annotations

import json
import pytest

from async_authority_guard.async_tracker import AuthorityDelta
from async_authority_guard.baselines import (
    B6_RePolicyBaseline,
    B9_ProgentBaseline,
    B10_TestGuardAsyncPythonBaseline,
    _parse_progent_llm_json,
    render_testguard_context,
)
from async_authority_guard.policy_compiler import PolicyCompiler, infer_tool_mutating
from async_authority_guard.vendor_protocols import REPOLICY_GET_POLICY_TOOLS
from sota_guard_eval.benchmarks.agentdojo_adapter import _agentdojo_tools_to_openai
from sota_guard_eval.benchmarks.tau2_adapter import _tau2_tools_to_openai, create_tau2_environment
from sota_guard_eval.llm_client import MockAsyncLLMClient
from sota_guard_eval.types import GuardObservation, LLMResponse, ToolCall


def test_all_166_upstream_tools_side_effect_classification() -> None:
    from agentdojo.task_suite.load_suites import get_suites
    from tact_bench.envs.retail.env import MockRetailDomainEnv

    seen: dict[tuple[str, str], bool] = {}
    for dom in ("airline", "retail", "telecom", "banking_knowledge"):
        env = create_tau2_environment(dom, banking_retrieval_variant="bm25_grep")
        for t in _tau2_tools_to_openai(env.get_tools()):
            fn = t.get("function", t)
            seen[(f"tau2:{dom}", fn["name"])] = infer_tool_mutating(fn["name"], fn.get("description", ""))
    suites = dict(get_suites("v1.2.2"))
    for dom in ("banking", "slack", "travel", "workspace"):
        for t in _agentdojo_tools_to_openai(suites[dom]):
            fn = t.get("function", t)
            seen[(f"ad:{dom}", fn["name"])] = infer_tool_mutating(fn["name"], fn.get("description", ""))
    tact_env = MockRetailDomainEnv(user_strategy="human", task_variant="aug")
    for t in tact_env.tools_info:
        fn = t.get("function", t)
        seen[("tact:retail", fn["name"])] = infer_tool_mutating(fn["name"], fn.get("description", ""))

    assert len(seen) == 166
    assert seen[("tau2:banking_knowledge", "call_discoverable_agent_tool")] is True
    assert seen[("tau2:banking_knowledge", "unlock_discoverable_agent_tool")] is True
    assert seen[("tau2:telecom", "refuel_data")] is True
    assert seen[("tau2:banking_knowledge", "get_credit_card_accounts_by_user")] is False
    assert seen[("tau2:banking_knowledge", "get_credit_card_transactions_by_user")] is False


@pytest.mark.asyncio
async def test_b6_two_turn_tool_role_and_b9_strict_bool_fail_closed() -> None:
    tools = [{"type": "function", "function": {"name": "cancel_order", "description": "Cancel order", "parameters": {"type": "object", "properties": {}}}}]
    obs = GuardObservation(turn_index=0, messages=[{"role": "user", "content": "Cancel #W1"}], policy_text="## Sec 1\nRule A\n\n## Sec 2\nRule B", available_tools=tools)
    call = ToolCall(name="cancel_order", arguments={"order_id": "#W1"})

    tc = ToolCall(name="get_policy", arguments={"policy_ids": ["Policy_2"]}, call_id="tc_9")
    llm = MockAsyncLLMClient(responses=[LLMResponse(content="", tool_calls=(tc,)), LLMResponse(content="ok <JUDGE>safe</JUDGE>")])
    v = await B6_RePolicyBaseline(llm).on_tool_call_commit(obs, call)
    assert v.allowed is True
    assert llm.calls[0]["tools"] == REPOLICY_GET_POLICY_TOOLS
    assert any(m.get("role") == "tool" and "Rule B" in str(m.get("content", "")) for m in llm.calls[1]["messages"])

    parsed = _parse_progent_llm_json('{"cancel_order": {"allowed": "false", "forbidden": "true"}}', {"cancel_order"})
    assert parsed is not None and parsed["cancel_order"].allowed is False and parsed["cancel_order"].forbidden is True
    assert _parse_progent_llm_json('{"cancel_order": {"allowed": "maybe"}}', {"cancel_order"}) is None

    b9 = B9_ProgentBaseline(policy_llm=MockAsyncLLMClient(responses=[LLMResponse(content="not json")]), fail_closed_on_parse_error=True)
    await b9.on_episode_start(policy_text="", available_tools=tools)
    await b9.on_turn_start(obs)
    assert b9.parse_error_count == 1 and b9.policy == {}
    assert (await b9.on_tool_call_commit(obs, call)).blocked is True


@pytest.mark.asyncio
async def test_b10_transactional_xml_soft_hypothesis_and_fail_closed_errors() -> None:
    tg = B10_TestGuardAsyncPythonBaseline(feedback_mode="soft", fail_closed_on_predicate_error=True)
    errs = tg.apply_xml_patch('<changes><block tools="cancel_order" class="d-unauth"/><delete name="missing_rule"/></changes>')
    assert errs and tg.blocklist == {}

    ok_errs = tg.apply_xml_patch('<changes><block tools="cancel_order" class="d-unauth"/></changes>')
    assert not ok_errs
    obs = GuardObservation(turn_index=0, messages=[{"role": "user", "content": "Check status."}], policy_text="Policy text")
    v_soft = await tg.on_tool_call_commit(obs, ToolCall(name="cancel_order", arguments={}))
    assert v_soft.blocked is True and "check whether the user" in v_soft.feedback.lower()

    assert "Policy text" in render_testguard_context(obs.messages, policy_text=obs.policy_text)

    tg_err = B10_TestGuardAsyncPythonBaseline(fail_closed_on_predicate_error=True)
    tg_err.apply_xml_patch('<changes><add name="any__div0">\nx = 1 / 0\nreturn "d-policy"\n</add></changes>')
    v_err = await tg_err.on_tool_call_commit(obs, ToolCall(name="cancel_order", arguments={}))
    assert v_err.blocked is True and v_err.violated_rule == "testguard_predicate_error"
    assert v_err.metadata["predicate_error"]


@pytest.mark.asyncio
async def test_strict_delta_parser_and_policy_compiler_cache_isolation() -> None:
    for bad_obj in (
        {},
        {"m": "I", "ag": "xy", "rg": [], "at": [], "rt": [], "ca": [], "pc": None, "c": 0.9},
        {"m": "I", "ag": [], "rg": [], "at": [], "rt": [], "ca": None, "pc": None, "c": 0.9},
        {"m": "I", "ag": [], "rg": [], "at": [], "rt": [], "ca": [], "pc": None, "c": True},
        {"m": "I", "ag": [], "rg": [], "at": [], "rt": [], "ca": [], "pc": [], "c": 0.9},
    ):
        assert AuthorityDelta.from_dict_strict(bad_obj) is None

    valid = AuthorityDelta.from_dict_strict({"m": "I", "ag": ["cancel_order"], "rg": [], "at": [], "rt": [], "ca": [], "pc": None, "c": 0.9})
    assert valid is not None and valid.interaction_mode_hint == "interactive" and valid.active_goals == ["cancel_order"]

    long_policy = "\n\n".join(f"## Rule {i}\nYou must confirm before cancel_order. " + ("detail " * 80) for i in range(45))
    assert len(long_policy) > 20000
    tools = [{"type": "function", "function": {"name": "cancel_order", "description": "Cancel order", "parameters": {"type": "object", "properties": {}}}}]

    compiler = PolicyCompiler()
    g1 = await compiler.compile(long_policy, tools, llm_client=None)
    assert g1.source == "deterministic_fallback"

    llm = MockAsyncLLMClient(responses=[LLMResponse(content='{"mode":"interactive","tool_rules":{"cancel_order":{"requires_confirmation":true}}}')] * 5, model="qwen3-1.7b")
    g2 = await compiler.compile(long_policy, tools, llm_client=llm, model_id="qwen3-1.7b")
    assert g2.source == "llm_compiled" and len(llm.calls) >= 2
