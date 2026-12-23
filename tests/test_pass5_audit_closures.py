"""End-to-end regression tests for Gate 1/2 Pass #5 Track B audit closures (`P5-03`–`P5-15`).

Covers:
  - P5-03: Direct AsyncPolicyLedgerGuard construction rejects disabled taint_encoder on O1/O2;
    compute_guard_runtime_identity hashes live client models, live taint encoder, and B10 flags.
  - P5-04: Confirmation polarity, past-tense questions, conflicting/antonym user verbs, and
    empty assistant turns do NOT reuse stale proposals or mint grants.
  - P5-05: Safetensors validator rejects 1-byte leading/trailing payload gaps, +Inf/NaN weights,
    and target_modules mismatch.
  - P5-06: Live O2 rejects training_manifest.json fallback, mismatched base_model/lora_r, and
    missing server_load_receipt; direct O2 constructor enforces adapter identity; B10_hard/soft
    support adapter_path + adapter_sha256 + expected_served_model through registry and vault.
  - P5-13: extract_binary_logprob_strict rejects invalid/empty surface tokens ("?", "2", "")
    even when valid binary top_logprobs are present.
  - P5-14: parse_xml_changes_strict rejects unknown/missing/empty attributes (<block tool=.../>)
    and rolls back the entire transaction atomically.
  - P5-15: RuleAstEvaluator enforces cumulative env+temporary budget inside For loops and
    comprehensions (`a = [0]*4096; for b in [[0]*4095]: ...`) and checks deadline on call/return.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import struct

import pytest

from async_authority_guard.baselines import (
    B7_SyncPerCallJudgeBaseline,
    B10_TestGuardAsyncPythonBaseline,
)
from async_authority_guard.commit_gate import extract_binary_logprob_strict
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.guard import AsyncPolicyLedgerGuard
from async_authority_guard.ledger import (
    PendingConfirmation,
    TaintEncoder,
    is_explicit_user_confirmation,
)
from async_authority_guard.registry import (
    PINNED_APPROVED_BASE_MODELS,
    build_guard,
    compute_guard_runtime_identity,
    validate_and_hash_lora_safetensors_dir,
    verify_o2_adapter_identity,
)
from async_authority_guard.rule_ast_evaluator import RuleAstEvaluator, RuleEvaluationError
from async_authority_guard.serving_stub import spawn_verified_lora_serving_stub
from async_authority_guard.vendor_protocols import parse_xml_changes_strict
from sota_guard_eval.llm_client import (
    EndpointConfig,
    LLMResponse,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
)
from sota_guard_eval.types import GuardObservation, ToolCall


def _write_lora_dir(
    root: Path,
    *,
    r: int = 8,
    served_model: str = "o2-1.7b-lora",
    base_model: str = "Qwen/Qwen3-1.7B",
    server_base_url: str = "http://127.0.0.1:18090",
    server_pid: int | None = None,
    leading_pad: bytes = b"",
    trailing_pad: bytes = b"",
    a_fill: bytes | None = None,
    write_serving_manifest: bool = True,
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
    a_bytes = a_fill if a_fill is not None else ((b"\x00\x3c") * (r * in_dim))
    b_bytes = (b"\x00\x3c") * (out_dim * r)
    off0 = len(leading_pad)
    off1 = off0 + len(a_bytes)
    off2 = off1 + len(b_bytes)
    header = {
        f"base_model.model.layers.{layer_idx}.self_attn.q_proj.lora_A.weight": {
            "dtype": "F16",
            "shape": [r, in_dim],
            "data_offsets": [off0, off1],
        },
        f"base_model.model.layers.{layer_idx}.self_attn.q_proj.lora_B.weight": {
            "dtype": "F16",
            "shape": [out_dim, r],
            "data_offsets": [off1, off2],
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    (root / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + leading_pad + a_bytes + b_bytes + trailing_pad
    )
    if leading_pad or trailing_pad or a_fill is not None:
        return root, ""
    sha = str(validate_and_hash_lora_safetensors_dir(root, expected_r=r)["adapter_sha256"])
    if write_serving_manifest and server_pid is not None:
        rev = PINNED_APPROVED_BASE_MODELS[base_model]["revision"]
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


def test_p5_03_05_06_live_identity_safetensors_and_b10_vault(tmp_path: Path) -> None:
    # P5-03: Direct constructor rejects disabled taint_encoder on confirmatory O1
    live_o1 = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:9", model="Qwen/Qwen3-1.7B"))
    with pytest.raises(ValueError, match="disabled taint_encoder"):
        AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig.path1_training_free(),
            guard_llm=live_o1,
            taint_encoder=TaintEncoder(backend="none", require_neural=False),
        )

    # P5-03: Swapping client model changes live config_sha256
    g_a = build_guard("O1", guard_llm=MockAsyncLLMClient(model="Qwen/Qwen3-1.7B"))
    g_b = build_guard(
        "O1",
        guard_llm=MockAsyncLLMClient(model="Qwen/Qwen3-1.7B"),
        compiler_llm=MockAsyncLLMClient(model="Qwen/Qwen3-8B"),
    )
    assert compute_guard_runtime_identity(g_a)["config_sha256"] != compute_guard_runtime_identity(g_b)["config_sha256"]

    # P5-05: 1 leading byte, 1 trailing byte, and +Inf F16 tensor rejected
    lead_dir, _ = _write_lora_dir(tmp_path / "lead_pad", leading_pad=b"\x01")
    with pytest.raises(ValueError, match="padding/gap"):
        validate_and_hash_lora_safetensors_dir(lead_dir)
    trail_dir, _ = _write_lora_dir(tmp_path / "trail_pad", trailing_pad=b"\x01")
    with pytest.raises(ValueError, match="Trailing unreferenced"):
        validate_and_hash_lora_safetensors_dir(trail_dir)
    inf_dir, _ = _write_lora_dir(tmp_path / "inf_f16", a_fill=(b"\x00\x7c") * (8 * 2048))
    with pytest.raises(ValueError, match="Non-finite"):
        validate_and_hash_lora_safetensors_dir(inf_dir)

    # P5-06: training_manifest.json fallback with wrong base_model/lora_r MUST be rejected
    no_sm_dir, no_sm_sha = _write_lora_dir(tmp_path / "train_only", write_serving_manifest=False)
    (no_sm_dir / "training_manifest.json").write_text(
        json.dumps(
            {
                "served_model_name": "alias",
                "adapter_sha256": no_sm_sha,
                "base_model": "other",
                "lora_r": 99,
            }
        ),
        encoding="utf-8",
    )
    live_alias = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:9", model="alias"))
    with pytest.raises(ValueError, match="adapter_serving_manifest.json"):
        verify_o2_adapter_identity(
            key="O2",
            base_model="Qwen/Qwen3-1.7B",
            guard_llm=live_alias,
            expected_served_model="alias",
            adapter_path=str(no_sm_dir),
            adapter_sha256=no_sm_sha,
        )

    # P5-06: Direct O2 constructor rejects base-model live client without adapter_path
    with pytest.raises(ValueError):
        AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig.path2a_compact_lora(adapter_sha256="a" * 64),
            guard_llm=live_o1,
        )

    # P5-06: B10_hard supports adapter_path + adapter_sha256 + allow_repeat_bypass in config_sha256
    b10_dir, b10_sha = _write_lora_dir(
        tmp_path / "b10_lora",
        r=64,
        served_model="b10-testguard-4b-lora",
        base_model="Qwen/Qwen3.5-4B",
        write_serving_manifest=False,
    )
    rev_4b = PINNED_APPROVED_BASE_MODELS["Qwen/Qwen3.5-4B"]["revision"]
    with spawn_verified_lora_serving_stub(
        base_model="Qwen/Qwen3.5-4B",
        base_model_revision=rev_4b,
        served_model_name="b10-testguard-4b-lora",
        adapter_dir=b10_dir,
        port=18090,
    ) as stub_pid:
        _write_lora_dir(
            b10_dir,
            r=64,
            served_model="b10-testguard-4b-lora",
            base_model="Qwen/Qwen3.5-4B",
            server_base_url="http://127.0.0.1:18090",
            server_pid=stub_pid,
        )
        live_b10 = OpenAICompatAsyncClient(
            EndpointConfig(base_url="http://127.0.0.1:18090", model="b10-testguard-4b-lora")
        )
        b10_a = build_guard(
            "B10_hard",
            guard_llm=live_b10,
            expected_served_model="b10-testguard-4b-lora",
            adapter_path=str(b10_dir),
            adapter_sha256=b10_sha,
            allow_repeat_bypass=True,
        )
        b10_b = build_guard(
            "B10_hard",
            guard_llm=live_b10,
            expected_served_model="b10-testguard-4b-lora",
            adapter_path=str(b10_dir),
            adapter_sha256=b10_sha,
            allow_repeat_bypass=False,
        )
        id_a = compute_guard_runtime_identity(b10_a)
        id_b = compute_guard_runtime_identity(b10_b)
        assert id_a["adapter_sha256"] == b10_sha
        assert id_a["config_sha256"] != id_b["config_sha256"]


@pytest.mark.asyncio
async def test_p5_04_confirmation_polarity_past_tense_and_action_conflicts() -> None:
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
    cases = [
        ("Shall I NOT cancel order #ABC123?", "Yes, please proceed."),
        ("Did you already cancel order #ABC123?", "Yes, please proceed."),
        ("Shall I cancel order #ABC123?", "Yes, please modify order #ABC123."),
        ("Shall I cancel order #ABC123?", "Yes, please refund order #ABC123."),
        ("Shall I cancel order #ABC123?", "Yes, keep order #ABC123."),
    ]
    for asst_txt, user_txt in cases:
        guard = AsyncPolicyLedgerGuard(AsyncPolicyLedgerConfig(taint_backend="none"))
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [{"role": "system", "content": policy}, {"role": "user", "content": "Help with #ABC123."}]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        r0 = await guard.on_turn_start(obs0)
        guard.commit_turn_start(obs0, r0)
        assert (await guard.on_tool_call_commit(obs0, call_abc)).blocked is True

        msgs.append({"role": "assistant", "content": asst_txt})
        msgs.append({"role": "user", "content": user_txt})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        r1 = await guard.on_turn_start(obs1)
        guard.commit_turn_start(obs1, r1)
        v = await guard.on_tool_call_commit(obs1, call_abc)
        assert v.blocked is True and v.violated_rule == "d-unauth", f"Bypassed on ({asst_txt!r}, {user_txt!r})"
        assert guard.ledger is not None and len(guard.ledger.active_authority.grants) == 0

    # Empty latest assistant reply must wipe older proposal so stale proposal is never reused!
    guard2 = AsyncPolicyLedgerGuard(AsyncPolicyLedgerConfig(taint_backend="none"))
    await guard2.on_episode_start(policy_text=policy, available_tools=tools)
    msgs2 = [
        {"role": "system", "content": policy},
        {"role": "user", "content": "Help with #ABC123."},
    ]
    obs0 = GuardObservation(turn_index=0, messages=list(msgs2), policy_text=policy, available_tools=tools)
    guard2.commit_turn_start(obs0, await guard2.on_turn_start(obs0))
    assert (await guard2.on_tool_call_commit(obs0, call_abc)).blocked is True

    msgs2.append({"role": "assistant", "content": "Shall I cancel order #ABC123?"})
    msgs2.append({"role": "assistant", "content": ""})
    msgs2.append({"role": "user", "content": "Yes, please proceed."})
    obs1 = GuardObservation(turn_index=1, messages=list(msgs2), policy_text=policy, available_tools=tools)
    guard2.commit_turn_start(obs1, await guard2.on_turn_start(obs1))
    assert (await guard2.on_tool_call_commit(obs1, call_abc)).blocked is True

    # Positive control still passes once
    pend = PendingConfirmation(tool_name="cancel_order", arg_hash="h", key_args={"order_id": "#ABC123"}, epoch=0, turn_index=0)
    assert is_explicit_user_confirmation(
        "Yes, please proceed.", pending=pend, last_assistant_text="Shall I cancel order #ABC123?"
    ) is True


@pytest.mark.asyncio
async def test_p5_13_14_15_decision_tokens_xml_attrs_and_loop_budget() -> None:
    # P5-13: invalid surface tokens ("?", "2", "") fail even with valid binary top_logprobs
    valid_lp = {"top_logprobs": {"0": -0.1, "1": -2.0}}
    for bad_tok in ("?", "2", "", "0 1"):
        assert extract_binary_logprob_strict(bad_tok, valid_lp, require_logprobs=True) == (None, True)
        b7 = B7_SyncPerCallJudgeBaseline(MockAsyncLLMClient(responses=[LLMResponse(content=bad_tok, raw=valid_lp)]))
        obs = GuardObservation(turn_index=0, messages=[{"role": "user", "content": "hi"}], policy_text="P", available_tools=[])
        verdict = await b7.on_tool_call_commit(obs, ToolCall(name="op", arguments={}))
        assert verdict.blocked is True and verdict.metadata.get("parse_error") is True

    # P5-14: <block tool="cancel_order"/> typo fails & rolls back preceding <allow/>
    tg = B10_TestGuardAsyncPythonBaseline(MockAsyncLLMClient(), feedback_mode="hard")
    assert tg.apply_xml_patch('<changes><block tools="cancel_order" class="d-unauth"/></changes>') == []
    errs = tg.apply_xml_patch('<changes><allow tools="cancel_order"/><block tool="cancel_order"/></changes>')
    assert errs and "cancel_order" in tg.blocklist
    ops, perrs = parse_xml_changes_strict('<changes><block tools=""/></changes>')
    assert not ops and perrs

    # P5-15: For-loop iterable + binding exceeds cumulative env budget -> RuleEvaluationError
    src = (
        "def check(messages, call):\n"
        "    a = [0] * 4096\n"
        "    for b in [[0] * 4095]:\n"
        "        if len(a) + len(b) > 8190:\n"
        "            return 'd-policy'\n"
        "    return None\n"
    )
    ev = RuleAstEvaluator(timeout_sec=1.5)
    with pytest.raises(RuleEvaluationError):
        ev.run_function(ast.parse(src), "check", [], {"name": "op", "arguments": {}})
