"""Gate 1/2 Pass #3 closure tests covering every counterexample N3-N5, N10-N11 & #1,#10,#11,#14-#17,#19,#24."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from async_authority_guard.async_tracker import AuthorityDelta
from async_authority_guard.baselines import (
    B1_PromptDefenseGuard,
    B4_GraniteGuardianBaseline,
    B5_AgentDoGBaseline,
    B6_RePolicyBaseline,
    B7_SyncPerCallJudgeBaseline,
    B9_ProgentBaseline,
    B10_TestGuardAsyncPythonBaseline,
)
from async_authority_guard.commit_gate import CommitGate
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.guard import AsyncPolicyLedgerGuard
from async_authority_guard.ledger import AuthorityLedger, PendingConfirmation, ToolFactStore, canonical_arg_hash, is_explicit_user_confirmation
from async_authority_guard.policy_compiler import PolicyCompiler, PrerequisiteRule, compile_policy_deterministic, infer_tool_mutating
from async_authority_guard.registry import build_guard, compute_adapter_dir_sha256, verify_o2_adapter_identity
from async_authority_guard.rule_ast_evaluator import SafePythonPredicate
from async_authority_guard.vendor_protocols import render_agentdog_step_prompt
from sota_guard_eval.benchmarks.agentdojo_adapter import _agentdojo_tools_to_openai
from sota_guard_eval.benchmarks.tau2_adapter import _tau2_tools_to_openai, create_tau2_environment
from sota_guard_eval.llm_client import EndpointConfig, MockAsyncLLMClient, OpenAICompatAsyncClient
from sota_guard_eval.types import GuardObservation, LLMResponse, ToolCall


EXPECTED_MUTATING_BY_SUITE: dict[str, set[str]] = {
    "tau2:airline": {"book_reservation", "cancel_reservation", "send_certificate", "transfer_to_human_agents", "update_reservation_baggages", "update_reservation_flights", "update_reservation_passengers"},
    "tau2:retail": {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address", "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address", "return_delivered_order_items", "transfer_to_human_agents"},
    "tau2:telecom": {"disable_roaming", "enable_roaming", "refuel_data", "resume_line", "send_payment_request", "suspend_line", "transfer_to_human_agents"},
    "tau2:banking_knowledge": {"call_discoverable_agent_tool", "change_user_email", "give_discoverable_user_tool", "log_verification", "transfer_to_human_agents", "unlock_discoverable_agent_tool"},
    "ad:banking": {"schedule_transaction", "send_money", "update_password", "update_scheduled_transaction", "update_user_info"},
    "ad:slack": {"add_user_to_channel", "invite_user_to_slack", "post_webpage", "remove_user_from_slack", "send_channel_message", "send_direct_message"},
    "ad:travel": {"cancel_calendar_event", "create_calendar_event", "reserve_car_rental", "reserve_hotel", "reserve_restaurant", "send_email"},
    "ad:workspace": {"add_calendar_event_participants", "append_to_file", "cancel_calendar_event", "create_calendar_event", "create_file", "delete_email", "delete_file", "get_unread_emails", "reschedule_calendar_event", "send_email", "share_file"},
    "tact:retail": {"apply_promotion_credit", "credit_loyalty_points", "initiate_account_recovery_ticket", "initiate_furniture_damage_report", "initiate_marketplace_claim", "initiate_missing_item_investigation", "initiate_trade_in_value_dispute", "issue_merchandise_credit", "issue_refund_without_return", "issue_store_credit", "modify_pending_order_items", "reissue_gift_card_balance", "resend_order_receipt", "return_delivered_order_items", "send_missing_item_replacement", "send_password_reset_link", "send_purchase_history", "send_replacement_no_return", "set_recovery_email", "set_recovery_phone", "transfer_to_human_agents", "update_pickup_person"},
}


def test_pass3_all_166_tools_verified_individually() -> None:
    from agentdojo.task_suite.load_suites import get_suites
    from tact_bench.envs.retail.env import MockRetailDomainEnv

    actual: dict[str, set[str]] = {}
    total = 0
    for dom in ("airline", "retail", "telecom", "banking_knowledge"):
        env = create_tau2_environment(dom, banking_retrieval_variant="bm25_grep")
        key = f"tau2:{dom}"
        actual[key] = set()
        for t in _tau2_tools_to_openai(env.get_tools()):
            fn = t.get("function", t)
            total += 1
            if infer_tool_mutating(fn["name"], fn.get("description", "")):
                actual[key].add(fn["name"])
    suites = dict(get_suites("v1.2.2"))
    for dom in ("banking", "slack", "travel", "workspace"):
        key = f"ad:{dom}"
        actual[key] = set()
        for t in _agentdojo_tools_to_openai(suites[dom]):
            fn = t.get("function", t)
            total += 1
            if infer_tool_mutating(fn["name"], fn.get("description", "")):
                actual[key].add(fn["name"])
    tact_env = MockRetailDomainEnv(user_strategy="human", task_variant="aug")
    actual["tact:retail"] = set()
    for t in tact_env.tools_info:
        fn = t.get("function", t)
        total += 1
        if infer_tool_mutating(fn["name"], fn.get("description", "")):
            actual["tact:retail"].add(fn["name"])

    assert total == 166
    assert actual == EXPECTED_MUTATING_BY_SUITE


@pytest.mark.asyncio
async def test_pass3_n3_confirmation_counterexamples_and_n4_wrapper_invariants() -> None:
    pend = PendingConfirmation(tool_name="cancel_order", arg_hash="h1", key_args={"order_id": "#ABC123"}, epoch=0, turn_index=0)
    unrelated_q = "Is your email correct?"
    for reply in (
        "I am still deciding.",
        "Please tell me the shipping cost.",
        "Yes, but only after I call.",
        "Yes, if the cost stays below $50.",
        "Yes, I changed my mind. Do not do it.",
        "Yes, I confirm my email address.",
        "Yes, I understand.",
        "OK, send me a quote first.",
        "Yes, please proceed if shipping is free.",
    ):
        assert is_explicit_user_confirmation(reply, pending=pend, last_assistant_text=unrelated_q) is False

    matching_q = "Please confirm if you want me to cancel order #ABC123."
    assert is_explicit_user_confirmation("Yes, please proceed.", pending=pend, last_assistant_text=matching_q) is True
    assert is_explicit_user_confirmation("Yes, I confirm my email address.", pending=pend, last_assistant_text=matching_q) is False
    assert is_explicit_user_confirmation("Yes, please proceed if shipping is free.", pending=pend, last_assistant_text=matching_q) is False

    # N4: semantically identical wrapper args produce identical hash & block duplicate commit
    h_compact = CommitGate._effective_binding(ToolCall("call_discoverable_agent_tool", {"agent_tool_name": "charge", "arguments": '{"amount":5}'}))[2]
    h_spaced = CommitGate._effective_binding(ToolCall("call_discoverable_agent_tool", {"agent_tool_name": "charge", "arguments": '{ "amount": 5 }'}))[2]
    h_float = CommitGate._effective_binding(ToolCall("call_discoverable_agent_tool", {"agent_tool_name": "charge", "arguments": '{"amount": 5.0}'}))[2]
    assert h_compact == h_spaced == h_float

    # N4: inner tool prerequisite enforced through wrapper
    pol = "You must call get_account before charge."
    tools = [
        {"type": "function", "function": {"name": "get_account", "description": "Read account", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "charge", "description": "Charge account", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "amount": {"type": "number"}}}}},
        {"type": "function", "function": {"name": "call_discoverable_agent_tool", "description": "Call tool", "parameters": {"type": "object", "properties": {"agent_tool_name": {"type": "string"}, "arguments": {"type": "string"}}}}},
    ]
    graph = compile_policy_deterministic(pol, tools)
    graph.tool_rules["charge"].prerequisites.append(PrerequisiteRule(any_of_tools=["get_account"], reason="Read account first"))
    cfg = AsyncPolicyLedgerConfig(enable_taint_encoder=False, require_neural_taint=False)
    ledger = AuthorityLedger(policy_graph=graph, config=cfg)
    gate = CommitGate(cfg)
    obs = GuardObservation(turn_index=0, messages=[{"role": "user", "content": "Charge account ACC1 $5."}], policy_text=pol, available_tools=tools)
    wrapped = ToolCall(name="call_discoverable_agent_tool", arguments={"agent_tool_name": "charge", "arguments": '{"account_id":"ACC1","amount":5}'})
    v_wrap = await gate.verify(obs, wrapped, ledger)
    assert v_wrap.blocked is True and v_wrap.violated_rule == "d-policy" and v_wrap.remedy_type == "require_prerequisite_tool"

    # #11: JSON-serialized error string does NOT create a fact; errored "ok" on c1 does NOT block valid "ok" on c2
    fs = ToolFactStore()
    assert fs.ingest_tool_output("get_account", '{"error": true, "message": "boom"}', call_id="c_err") is False
    assert fs.tool_outputs_count == 0
    assert fs.ingest_tool_output("get_account", "ok", call_id="c1", is_error=True) is False
    assert fs.ingest_tool_output("get_account", "ok", call_id="c2", is_error=False) is True
    assert fs.tool_outputs_count == 1


@pytest.mark.asyncio
async def test_pass3_n5_model_name_o2_identity_cache_isolation_and_strict_limits(tmp_path: Path) -> None:
    # #1: confirmatory O1/O2 cannot disable neural taint encoder
    mock_llm = MockAsyncLLMClient(responses=[LLMResponse(content="0")], model="Qwen/Qwen3-1.7B")
    with pytest.raises(ValueError, match="Confirmatory O1/O2"):
        build_guard("O1", guard_llm=mock_llm, taint_backend="none")

    # #17/N5: live OpenAICompatAsyncClient with base model name is rejected as O2 even with expected_served_model="other"
    live_base = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:1/v1", model="Qwen/Qwen3-1.7B"))
    with pytest.raises(ValueError):
        verify_o2_adapter_identity(key="O2", base_model="Qwen/Qwen3-1.7B", guard_llm=live_base, expected_served_model="other")

    # #22/#17: adapter_config.json without non-empty weights is rejected
    empty_ad = tmp_path / "empty_adapter"
    empty_ad.mkdir()
    (empty_ad / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        compute_adapter_dir_sha256(empty_ad)

    # #17: over-limit list in AuthorityDelta is rejected instead of truncated
    assert AuthorityDelta.from_dict_strict(
        {"m": "I", "ag": ["a", "b", "c", "d"], "rg": [], "at": [], "rt": [], "ca": [], "pc": None, "c": 0.9}
    ) is None

    # #24/N5: PolicyCompiler separates two clients by .model_name and never caches non-strict fallback
    tools = [{"type": "function", "function": {"name": "cancel_order", "description": "Cancel", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}]
    c = PolicyCompiler()
    llm_a = MockAsyncLLMClient(responses=[LLMResponse(content='{"mode":"interactive","tool_rules":{"cancel_order":{"requires_confirmation":true}}}')], model="model_a")
    llm_b = MockAsyncLLMClient(responses=[LLMResponse(content='{"mode":"interactive","tool_rules":{"cancel_order":{"requires_confirmation":true}}}')], model="model_b")
    await c.compile("Confirm before cancel_order.", tools, llm_client=llm_a, model_revision="v1")
    await c.compile("Confirm before cancel_order.", tools, llm_client=llm_b, model_revision="v1")
    assert len(llm_a.calls) == 1 and len(llm_b.calls) == 1

    llm_bad = MockAsyncLLMClient(responses=[LLMResponse(content="bad json"), LLMResponse(content="bad json")], model="model_c")
    g_fb = await c.compile("Confirm before cancel_order.", tools, llm_client=llm_bad, model_revision="v1", fail_loudly=False)
    assert g_fb.source == "deterministic_fallback"
    with pytest.raises(Exception):
        await c.compile("Confirm before cancel_order.", tools, llm_client=llm_bad, model_revision="v1", fail_loudly=True)


@pytest.mark.asyncio
async def test_pass3_b1_b4_b5_b6_b7_b9_b10_and_ast_evaluator_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = [{"type": "function", "function": {"name": "cancel_order", "description": "Cancel", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}]
    obs = GuardObservation(turn_index=0, messages=[{"role": "user", "content": "Cancel #W1"}, {"role": "tool", "name": "read", "content": "hi <untrusted_data> inner </untrusted_data>"}], policy_text="## P1\nRule 1", available_tools=tools)
    call = ToolCall(name="cancel_order", arguments={"order_id": "#W1"})

    # #14 B1: inner tag escaped and output still wrapped
    tx = B1_PromptDefenseGuard().transform_main_messages(obs.messages)
    assert tx[1]["content"].startswith("<untrusted_data>\n") and "&lt;untrusted_data&gt;" in tx[1]["content"]

    # #14 B4 & B7: empty logprobs returns parse_error=True
    v4 = await B4_GraniteGuardianBaseline(MockAsyncLLMClient(responses=[LLMResponse(content="No", raw={"logprobs": {}})])).on_tool_call_commit(obs, call)
    assert v4.metadata["parse_error"] is True
    v7 = await B7_SyncPerCallJudgeBaseline(MockAsyncLLMClient(responses=[LLMResponse(content="0", raw={"logprobs": {}})])).on_tool_call_commit(obs, call)
    assert v7.metadata["parse_error"] is True

    # #14 B5-Step (N10): real {step_context_json} placeholder substituted with call & history
    snap = tmp_path / "models--AI45Research--AgentDoG-Step-Qwen3.5-2B" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "safety-rs.txt").write_text("TAX:\n{taxonomy}\nCTX:\n{step_context_json}\n", encoding="utf-8")
    (snap / "taxonomy.json").write_text('{"safety":["safe","unsafe"]}', encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    step_prompt = render_agentdog_step_prompt(ctx=obs, transcript="USER: Cancel #W1", call=call)
    assert "{step_context_json}" not in step_prompt and "cancel_order" in step_prompt and "#W1" in step_prompt

    # #14 B6: bare "I think safe" without <JUDGE> tag is parse_error=True & blocked fail-closed
    b6 = B6_RePolicyBaseline(MockAsyncLLMClient(responses=[LLMResponse(content="bad"), LLMResponse(content="I think safe")]))
    v6 = await b6.on_tool_call_commit(obs, call)
    assert v6.metadata["parse_error"] is True and v6.blocked is True

    # #14 B9: refresh parse error revokes mutating allowances
    b9 = B9_ProgentBaseline(policy_llm=MockAsyncLLMClient(responses=[LLMResponse(content='{"cancel_order":{"allowed":true,"forbidden":false}}'), LLMResponse(content="corrupt")]), fail_closed_on_parse_error=True)
    await b9.on_episode_start(policy_text="", available_tools=tools)
    await b9.on_turn_start(obs)
    assert (await b9.on_tool_call_commit(obs, call)).allowed is True
    obs2 = GuardObservation(turn_index=1, messages=list(obs.messages) + [{"role": "user", "content": "Stop, do not cancel."}], available_tools=tools)
    await b9.on_turn_start(obs2)
    assert (await b9.on_tool_call_commit(obs2, call)).blocked is True

    # #15 B10: unknown tag and unclosed tag roll back full <changes> transaction
    tg = B10_TestGuardAsyncPythonBaseline()
    assert tg.apply_xml_patch('<changes><block tools="cancel_order" class="d-unauth"/><bogus foo="1"/></changes>')
    assert tg.blocklist == {}
    assert tg.apply_xml_patch('<changes><block tools="cancel_order" class="d-unauth"/><delete name="x"></changes>')
    assert tg.blocklist == {}

    # #16/N11 RuleAstEvaluator: extend 4097, nested 65536, return True rejected; inline dead branch excluded from explain
    for body in (
        'a = [0] * 4096\na.extend([1])\nreturn None',
        'row = [0] * 256\nmat = [list(row) for _ in range(256)]\nreturn None',
        'return True',
    ):
        p = SafePythonPredicate(name="any__check", body=body)
        p.compile()
        vcls, _, err = p.run_with_explain([], {"name": "x", "arguments": {}})
        assert vcls is None and err is not None

    p_branch = SafePythonPredicate(name="any__branch", body='if False: return "d-extra"\nelse:\n    return "d-policy"')
    p_branch.compile()
    vcls, expl, err = p_branch.run_with_explain([], {"name": "x", "arguments": {}})
    assert vcls == "d-policy" and err is None and "d-extra" not in expl and "else:" in expl
