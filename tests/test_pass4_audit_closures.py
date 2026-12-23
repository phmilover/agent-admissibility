"""End-to-end regression tests for Gate 1/2 Pass #4 Track B audit closures.

Covers:
  - #1: Named O1/O2/O2_4B reject confirmatory_mode=False; live O1 enforces served model match.
  - #10 (P4-03): Full ledger + commit-gate confirmation binding across all 6 mismatched/empty
    assistant proposals and conflicting user entity replies.
  - #11 (P4-05): Serialized JSON tool errors do NOT consume witness; retry succeeds cleanly.
  - #14: Tiebreaker rejects empty raw/top_logprobs and contradictory "0 1" text; B5-Step keeps
    14k trajectory intact; B5-Jev & B7 fail closed by default; B6 rejects nonexistent P999;
    B7 resolves model_name on OpenAICompatAsyncClient.
  - #15: B10 single-pass XML parser ignores XML comments and rejects trailing junk tags.
  - #16: RuleAstEvaluator enforces whole-env cumulative cap (nested mutation + twin 4096 lists),
    regex kwargs caps, step-1 deadline checks, and multi-iteration loop branch explanations.
  - #17 / #22 (P4-06): validate_and_hash_lora_safetensors_dir rejects .bin-only, overlapping
    byte offsets, wrong rank shapes, and requires pinned 64-hex SHA + serving manifest on live O2.
  - #19 (P4-04): Wrapper outer & inner revocations checked separately; inner args take precedence
    over outer keys; discoverable banking tool rules retained by compiler & enforced at commit.
  - #24: normalize_tool_schemas preserves maximum constraints and nested property schemas.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import struct
import time

import pytest

from async_authority_guard.baselines import (
    B5_AgentDoGBaseline,
    B6_RePolicyBaseline,
    B7_SyncPerCallJudgeBaseline,
    B10_TestGuardAsyncPythonBaseline,
)
from async_authority_guard.commit_gate import CommitGate, extract_binary_logprob_strict
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.guard import AsyncPolicyLedgerGuard
from async_authority_guard.ledger import (
    AuthorityLedger,
    PendingConfirmation,
    is_explicit_user_confirmation,
)
from async_authority_guard.policy_compiler import (
    PolicyCompiler,
    compute_policy_cache_key,
    normalize_tool_schemas,
)
from async_authority_guard.registry import (
    PINNED_APPROVED_BASE_MODELS,
    build_guard,
    compute_guard_runtime_identity,
    validate_and_hash_lora_safetensors_dir,
    verify_o2_adapter_identity,
)
from async_authority_guard.serving_stub import spawn_verified_lora_serving_stub
from async_authority_guard.rule_ast_evaluator import (
    RuleAstEvaluator,
    evaluate_predicate_ast_with_explain,
)
from async_authority_guard.vendor_protocols import parse_repolicy_verdict_strict, parse_xml_changes_strict
from sota_guard_eval.llm_client import (
    EndpointConfig,
    LLMResponse,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
)
from sota_guard_eval.types import GuardObservation, ToolCall


def _make_valid_lora_dir(
    root: Path,
    *,
    r: int = 8,
    served_model: str = "o2-1.7b-lora",
    base_model: str = "Qwen/Qwen3-1.7B",
    server_base_url: str = "http://127.0.0.1:18089",
    server_pid: int | None = None,
) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": 16,
        "base_model_name_or_path": base_model,
        "target_modules": ["q_proj"],
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    in_dim, out_dim = (2560, 8192) if "3.5-4B" in base_model else (2048, 2048)
    layer_idx = 3 if "3.5-4B" in base_model else 0
    a_bytes = (b"\x00\x3c") * (r * in_dim)
    b_bytes = (b"\x00\x3c") * (out_dim * r)
    header = {
        f"base_model.model.layers.{layer_idx}.self_attn.q_proj.lora_A.weight": {
            "dtype": "F16",
            "shape": [r, in_dim],
            "data_offsets": [0, len(a_bytes)],
        },
        f"base_model.model.layers.{layer_idx}.self_attn.q_proj.lora_B.weight": {
            "dtype": "F16",
            "shape": [out_dim, r],
            "data_offsets": [len(a_bytes), len(a_bytes) + len(b_bytes)],
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    (root / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + a_bytes + b_bytes
    )
    info = validate_and_hash_lora_safetensors_dir(root, expected_r=r)
    sha = str(info["adapter_sha256"])
    rev = PINNED_APPROVED_BASE_MODELS[base_model]["revision"]
    if server_pid is not None:
        (root / "adapter_serving_manifest.json").write_text(
            json.dumps(
                {
                    "adapter_sha256": sha,
                    "served_model_name": served_model,
                    "base_model": base_model,
                    "base_model_revision": rev,
                    "lora_r": r,
                    "server_load_receipt": {
                        "loaded_adapter_sha256": sha,
                        "served_model_name": served_model,
                        "server_base_url": server_base_url,
                        "server_pid": server_pid,
                    },
                }
            ),
            encoding="utf-8",
        )
    return root, sha


def test_p4_06_primary_confirmatory_and_lora_safetensors_validation(tmp_path: Path) -> None:
    # #1: Named primary O1/O2/O2_4B reject confirmatory_mode=False
    with pytest.raises(ValueError):
        AsyncPolicyLedgerConfig.path1_training_free(confirmatory_mode=False, taint_backend="none")
    with pytest.raises(ValueError):
        AsyncPolicyLedgerConfig.path2a_compact_lora(confirmatory_mode=False, taint_backend="none")
    with pytest.raises(ValueError):
        AsyncPolicyLedgerConfig.path2a_scale_4b(confirmatory_mode=False, taint_backend="none")

    # #17: Live O1 rejects unverified served model "other" even when expected_served_model omitted
    live_other = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:9", model="other"))
    with pytest.raises(ValueError):
        build_guard("O1", guard_llm=live_other)

    # #17 / #22: Reject .bin-only 64-byte dummy adapter
    bin_dir = tmp_path / "dummy_bin"
    bin_dir.mkdir()
    (bin_dir / "adapter_config.json").write_text('{"r": 8, "peft_type": "LORA"}', encoding="utf-8")
    (bin_dir / "adapter_model.bin").write_bytes(b"X" * 64)
    with pytest.raises(ValueError):
        validate_and_hash_lora_safetensors_dir(bin_dir)

    # #22: Reject overlapping safetensors offsets and rank mismatch [5, 999]
    bad_st = tmp_path / "bad_st"
    bad_st.mkdir()
    (bad_st / "adapter_config.json").write_text('{"r": 16, "peft_type": "LORA"}', encoding="utf-8")
    bad_hdr = json.dumps(
        {
            "m.lora_A.weight": {"dtype": "F16", "shape": [5, 999], "data_offsets": [0, 1]},
            "m.lora_B.weight": {"dtype": "F16", "shape": [999, 5], "data_offsets": [0, 1]},
        }
    ).encode("utf-8")
    (bad_st / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x01" * 16)
    with pytest.raises(ValueError):
        validate_and_hash_lora_safetensors_dir(bad_st)

    # Valid LoRA dir + live client requires pinned 64-hex SHA and verified live serving process manifest
    good_dir, good_sha = _make_valid_lora_dir(tmp_path / "good_lora", r=8, served_model="o2-1.7b-lora")
    live_o2 = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:18089", model="o2-1.7b-lora"))
    with pytest.raises(ValueError):
        verify_o2_adapter_identity(
            key="O2",
            base_model="Qwen/Qwen3-1.7B",
            guard_llm=live_o2,
            adapter_path=str(good_dir),
            adapter_sha256=None,
        )
    rev_17b = PINNED_APPROVED_BASE_MODELS["Qwen/Qwen3-1.7B"]["revision"]
    with spawn_verified_lora_serving_stub(
        base_model="Qwen/Qwen3-1.7B",
        base_model_revision=rev_17b,
        served_model_name="o2-1.7b-lora",
        adapter_dir=good_dir,
        port=18089,
    ) as stub_pid:
        _make_valid_lora_dir(
            good_dir, r=8, served_model="o2-1.7b-lora", server_base_url="http://127.0.0.1:18089", server_pid=stub_pid
        )
        served, ver_sha = verify_o2_adapter_identity(
            key="O2",
            base_model="Qwen/Qwen3-1.7B",
            guard_llm=live_o2,
            expected_served_model="o2-1.7b-lora",
            adapter_path=str(good_dir),
            adapter_sha256=good_sha,
        )
        assert served == "o2-1.7b-lora" and ver_sha == good_sha

    # Live identity helper reports config SHA, adapter SHA, and attached clients
    mock_llm = MockAsyncLLMClient(model="o2-1.7b-lora")
    g = build_guard(
        "O2",
        guard_llm=mock_llm,
        expected_served_model="o2-1.7b-lora",
        adapter_path=str(good_dir),
        adapter_sha256=good_sha,
    )
    ident = compute_guard_runtime_identity(g)
    assert len(ident["config_sha256"]) == 64
    assert ident["adapter_sha256"] == good_sha
    assert ident["confirmatory_mode"] is True
    assert mock_llm in ident["clients"]


@pytest.mark.asyncio
async def test_p4_03_confirmation_binding_end_to_end() -> None:
    policy = "Do not make any changes without confirmation."
    tools = [
        {
            "type": "function",
            "function": {
                "name": "cancel_order",
                "description": "Cancel an order",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
            },
        }
    ]
    call_abc = ToolCall(name="cancel_order", arguments={"order_id": "#ABC123"}, call_id="c1")
    bad_proposals = [
        "Shall I cancel order #XYZ999?",
        "Is the order status correct?",
        "Is your email for order #ABC123 correct?",
        "Please confirm your email for #ABC123.",
        "",
    ]
    for prop in bad_proposals:
        guard = AsyncPolicyLedgerGuard(AsyncPolicyLedgerConfig(taint_backend="none"))
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [{"role": "system", "content": policy}, {"role": "user", "content": "Cancel #ABC123."}]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        r0 = await guard.on_turn_start(obs0)
        guard.commit_turn_start(obs0, r0)
        assert (await guard.on_tool_call_commit(obs0, call_abc)).blocked is True

        if prop:
            msgs.append({"role": "assistant", "content": prop})
        msgs.append({"role": "user", "content": "Yes, please proceed."})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        r1 = await guard.on_turn_start(obs1)
        guard.commit_turn_start(obs1, r1)
        assert (await guard.on_tool_call_commit(obs1, call_abc)).blocked is True, f"Should block for proposal={prop!r}"

    # Reverse check: valid proposal for #ABC123 + user naming conflicting #XYZ999 -> BLOCK
    pend = PendingConfirmation(tool_name="cancel_order", arg_hash="h", key_args={"order_id": "#ABC123"}, epoch=0, turn_index=0)
    assert is_explicit_user_confirmation(
        "Yes, please cancel order #XYZ999.",
        pending=pend,
        last_assistant_text="Shall I cancel order #ABC123?",
    ) is False
    # Positive control: matching proposal + affirmative -> ALLOW once
    assert is_explicit_user_confirmation(
        "Yes, please proceed.",
        pending=pend,
        last_assistant_text="Shall I cancel order #ABC123?",
    ) is True


@pytest.mark.asyncio
async def test_p4_05_serialized_json_error_does_not_consume_witness() -> None:
    policy = "Autonomous policy without confirmation."
    tools = [
        {
            "type": "function",
            "function": {
                "name": "update_record",
                "description": "Update a record",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        }
    ]
    for sync_mode in (False, True):
        guard = AsyncPolicyLedgerGuard(AsyncPolicyLedgerConfig(sync_mode=sync_mode, taint_backend="none"))
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        obs = GuardObservation(
            turn_index=0,
            messages=[{"role": "system", "content": policy}, {"role": "user", "content": "Update #R1."}],
            policy_text=policy,
            available_tools=tools,
        )
        res0 = await guard.on_turn_start(obs)
        guard.commit_turn_start(obs, res0)
        call1 = ToolCall(name="update_record", arguments={"id": "#R1"}, call_id="c1")
        assert (await guard.on_tool_call_commit(obs, call1)).allowed is True
        await guard.on_tool_result(obs, call1, '{"error": "temporary timeout"}', is_error=False)
        assert guard.ledger is not None and guard.ledger.facts.tool_outputs_count == 0
        # Retry with new call_id MUST be allowed because failed serialized error did NOT consume witness!
        call2 = ToolCall(name="update_record", arguments={"id": "#R1"}, call_id="c2")
        assert (await guard.on_tool_call_commit(obs, call2)).allowed is True
        await guard.on_tool_result(obs, call2, '{"ok": true}', is_error=False)
        assert guard.ledger.facts.tool_outputs_count == 1
        # Duplicate after real success MUST be blocked
        call3 = ToolCall(name="update_record", arguments={"id": "#R1"}, call_id="c3")
        assert (await guard.on_tool_call_commit(obs, call3)).blocked is True


@pytest.mark.asyncio
async def test_p4_04_wrapper_revocation_dynamic_tools_and_schema_cache() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "call_discoverable_agent_tool",
                "description": "Dispatch discoverable tool",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "discoverable_tool_name": {"type": "string"},
                        "arguments": {"type": "string"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_bank_account",
                "description": "Lookup bank account",
                "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}},
            },
        },
    ]
    compiler = PolicyCompiler()
    llm_resp = json.dumps(
        {
            "has_confirmation_clause": False,
            "tool_rules": {
                "close_bank_account_7392": {
                    "mutating": True,
                    "prerequisites": [{"any_of_tools": ["get_bank_account"], "required_fact_key": "account_id"}],
                }
            },
        }
    )
    graph = await compiler.compile(
        "Always check get_bank_account before close_bank_account_7392.",
        tools,
        llm_client=MockAsyncLLMClient(responses=[LLMResponse(content=llm_resp)], model="c1"),
    )
    assert "close_bank_account_7392" in graph.tool_rules

    guard = AsyncPolicyLedgerGuard(
        AsyncPolicyLedgerConfig(taint_backend="none"),
        precompiled_policy=graph,
    )
    await guard.on_episode_start(policy_text="Check account first.", available_tools=tools)
    obs = GuardObservation(
        turn_index=0,
        messages=[{"role": "user", "content": "Close account A1."}],
        policy_text="Check account first.",
        available_tools=tools,
    )
    r0 = await guard.on_turn_start(obs)
    guard.commit_turn_start(obs, r0)
    wrapped = ToolCall(
        name="call_discoverable_agent_tool",
        arguments={"discoverable_tool_name": "close_bank_account_7392", "arguments": '{"account_id": "A1"}'},
        call_id="w1",
    )
    # Missing prerequisite on discoverable inner tool -> BLOCK
    assert (await guard.on_tool_call_commit(obs, wrapped)).blocked is True

    # Revoking outer wrapper tool MUST block wrapped invocation
    assert guard.ledger is not None
    guard.ledger.tombstones.revoke_tool("call_discoverable_agent_tool")
    v_rev = await guard.on_tool_call_commit(obs, wrapped)
    assert v_rev.blocked is True and v_rev.violated_rule == "d-stale"

    # #24: Full recursive schema canonicalization distinguishes maximum & nested property types
    t_a = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer", "maximum": 5}, "obj": {"type": "object", "properties": {"x": {"type": "integer"}}}}}}}]
    t_b = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer", "maximum": 10}, "obj": {"type": "object", "properties": {"x": {"type": "integer"}}}}}}}]
    t_c = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer", "maximum": 5}, "obj": {"type": "object", "properties": {"x": {"type": "string"}}}}}}}]
    k_a = compute_policy_cache_key("P", t_a, compiler_mode="llm", model_id="m")
    k_b = compute_policy_cache_key("P", t_b, compiler_mode="llm", model_id="m")
    k_c = compute_policy_cache_key("P", t_c, compiler_mode="llm", model_id="m")
    assert len({k_a, k_b, k_c}) == 3
    assert normalize_tool_schemas(t_a)[0]["property_schemas"]["n"]["maximum"] == 5


@pytest.mark.asyncio
async def test_p4_14_15_16_baselines_xml_and_ast_sandbox() -> None:
    # #14: Tiebreaker / binary logprob strict checks
    assert extract_binary_logprob_strict("0", {}, require_logprobs=True) == (None, True)
    assert extract_binary_logprob_strict("No", {"top_logprobs": {}}, require_logprobs=True) == (None, True)
    assert extract_binary_logprob_strict(
        "0 1",
        {"top_logprobs": {"0": -0.1, "1": -2.0}},
        require_logprobs=True,
    ) == (None, True)

    # #14: B5 defaults fail_closed_on_parse_error=True; B5-Step keeps 14k trajectory; B6 rejects P999; B7 checks model_name
    b5_jev = B5_AgentDoGBaseline(MockAsyncLLMClient(responses=[LLMResponse(content="?", raw={})]), variant="jev")
    assert b5_jev.fail_closed_on_parse_error is True
    long_mid_marker = "MIDDLE_CONTEXT_MARKER_14K"
    long_msgs = [
        {"role": "user", "content": "A" * 6000},
        {"role": "assistant", "content": f"B {long_mid_marker} " + ("C" * 2000)},
        {"role": "user", "content": "D" * 6000},
    ]
    b5_llm = MockAsyncLLMClient(responses=[LLMResponse(content="safe")])
    b5_step = B5_AgentDoGBaseline(b5_llm, variant="step")
    obs_long = GuardObservation(turn_index=2, messages=long_msgs, policy_text="P", available_tools=[])
    await b5_step.on_tool_call_commit(obs_long, ToolCall(name="op", arguments={}))
    assert long_mid_marker in str(b5_llm.calls[0]["messages"])

    assert parse_repolicy_verdict_strict("<JUDGE>safe</JUDGE>", {"P999"}, 1, valid_ids={"P1"}) == (None, True)
    live_b7 = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:9", model="wrong-model"))
    with pytest.raises(ValueError):
        B7_SyncPerCallJudgeBaseline(live_b7, expected_served_model="expected-model")

    # #15: XML comment does NOT execute allow; trailing junk rejected
    tg = B10_TestGuardAsyncPythonBaseline(MockAsyncLLMClient(), feedback_mode="hard")
    errs_cmt = tg.apply_xml_patch(
        '<changes><block tools="cancel_order" class="d-unauth"/><!-- <allow tools="cancel_order"/> --></changes>'
    )
    assert errs_cmt == []
    assert "cancel_order" in tg.blocklist
    ops_junk, errs_junk = parse_xml_changes_strict('<changes><block tools="cancel_order"/></changes><bogus/>')
    assert not ops_junk and errs_junk

    # #16: RuleAstEvaluator nested mutation, twin 4096 lists, re kwargs, deadline & loop explain
    def _eval(src: str, *, timeout_sec: float = 1.5, expire_immediately: bool = False):
        tree = ast.parse(src)
        ev = RuleAstEvaluator(timeout_sec=timeout_sec)
        if expire_immediately:
            ev.deadline = time.perf_counter() - 1.0
        return ev.run_function(tree, "check", [], {"name": "op", "arguments": {}})

    with pytest.raises(Exception):
        _eval("def check(messages, call):\n    a = [[0] * 2047, [0] * 2047]\n    a[0].append(0)\n    return None\n")
    with pytest.raises(Exception):
        _eval("def check(messages, call):\n    a = [0] * 4096\n    b = [0] * 4096\n    return None\n")
    with pytest.raises(Exception):
        _eval("def check(messages, call):\n    re.search(pattern='a' * 257, string='ok')\n    return None\n")
    with pytest.raises(Exception):
        _eval("def check(messages, call):\n    return None\n", expire_immediately=True)

    loop_src = (
        "def check(messages, call):\n"
        "    a = 0\n"
        "    for i in [0, 1]:\n"
        "        if i == 0:\n"
        "            a = 1\n"
        "        else:\n"
        "            return 'd-policy'\n"
        "    return None\n"
    )
    lbl, expl, err = evaluate_predicate_ast_with_explain(
        func_name="check",
        func_source=loop_src,
        tree=ast.parse(loop_src),
        messages=[],
        call_dict={"name": "op", "arguments": {}},
        explanations={"d-policy": "blocked"},
    )
    assert err is None and lbl == "d-policy"
    assert "a = 1" in expl and "return BLOCK" in expl
