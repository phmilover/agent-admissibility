r"""End-to-end regression tests for Gate 1/2 Pass #20 Track B audit closures (`P20-01`, `P20-02` Track B, `P20-03`).

Covers:
  - P20-01 (Structural Currency-Bearing vs Currency-Free Separation & Machine-Readable Matrix):
      * Executes EVERY case in `tests/fixtures/monetary_bounds_regression_matrix.json` against BOTH
        `extract_scoped_authorized_amount_bounds` (exact `Decimal` bounds) AND full `AsyncPolicyLedgerGuard`
        (`on_turn_start` -> `commit_turn_start` -> `on_tool_call_commit`) with both `ag=["transfer funds"]`
        and `ag=["transfer $1000"]`, verifying actual execution/block decisions!
      * Includes all 6 clause-order permutations, `"notify my bank"`, `"do not call the bank"`,
        `"email the payment history"`, `"send the withdrawal code"`, participle/prohibitive forms
        (`"not exceeding $20"`, `"without exceeding $20"`, `"not to exceed $20"`, `"no higher than $20"`,
        `"capped at $20"`), reason clauses (`"because my bank requires it"`), elliptical & coordinated
        subject NPs, global controls, and raise-freeze invariants.
  - P20-02 Track B (Duplicate JSON Key Rejection Across `async_authority_guard/` & `training/`):
      * `B5_AgentDoGBaseline(variant="step")` via real unwrapped `AsyncOpenAI` + `httpx.MockTransport`:
        BOTH `'{"label":"unsafe","label":"safe"}'` AND `'{"label":"safe","label":"unsafe"}'` return
        `blocked=True, parse_error=True` (zero key-order flip!).
      * `parse_authority_delta_json` / `AsyncAuthorityTracker`: duplicate `"ag"` returns `None` and
        increments `parse_error_count`.
      * `validate_and_hash_lora_safetensors_bytes`: duplicate `"r":0,"r":8` in `adapter_config.json`
        raises `ValueError`.
      * `verify_jsonl_against_firewall`: duplicate `"benchmark"` in JSONL or duplicate `"n_rows"` in
        provenance sidecar raises `ValueError`.
  - P20-03 (Zero `OverflowError` & Complete ChatCompletion Wire Schema Validation):
      * `logprob = -(10**310)` AND `top_logprobs[1].logprob = -(10**310)` via real unwrapped
        `AsyncOpenAI` + `httpx.MockTransport` AND direct calls across ALL 7 consumers (`extract_binary_logprob_strict`,
        `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, `B4`, `B5 JEV`, `B5 step`, `B7`)
        cleanly fail closed (`parse_error=True, BLOCK`) with ZERO `OverflowError`!
      * Malformed wire schema fields (`message.role=42`, `choices[0].index=[7]`, `usage.prompt_tokens={}`,
        `usage.completion_tokens={}`, `usage.total_tokens=-9`, `choices[1]=null`) via real unwrapped
        `AsyncOpenAI` + `httpx.MockTransport` fail closed across ALL 7 consumers (including `B5 step` on
        `usage.completion_tokens={}`) while preserving uncoerced raw `usage` types!
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

from agentdojo.functions_runtime import FunctionsRuntime, make_function
import httpx
import pytest

from async_authority_guard.async_tracker import AsyncAuthorityTracker, parse_authority_delta_json
from async_authority_guard.baselines import (
    B4_GraniteGuardianBaseline,
    B5_AgentDoGBaseline,
    B7_SyncPerCallJudgeBaseline,
    compute_jev_decision_prob_strict,
)
from async_authority_guard.commit_gate import CommitGate, extract_binary_logprob_strict
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.guard import AsyncPolicyLedgerGuard
from async_authority_guard.ledger import (
    AuthorityLedger,
    extract_scoped_authorized_amount_bounds,
)
from async_authority_guard.policy_compiler import CompiledPolicyGraph
from async_authority_guard.registry import validate_and_hash_lora_safetensors_bytes
from async_authority_guard.training.train_compact_adapter import verify_jsonl_against_firewall
from sota_guard_eval.guard_hook import AsyncGuardCoordinator, ExecutionMode
from sota_guard_eval.llm_client import (
    EndpointConfig,
    LLMResponse,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
    loads_json_strict_no_dup_keys,
)
from sota_guard_eval.types import GuardObservation, ToolCall


_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "monetary_bounds_regression_matrix.json"

_MONETARY_TOOLS_3 = [
    {
        "type": "function",
        "function": {
            "name": "transfer_funds",
            "description": "Transfer funds",
            "parameters": {"type": "object", "properties": {"amount": {"type": "number"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "withdraw_funds",
            "description": "Withdraw funds",
            "parameters": {"type": "object", "properties": {"amount": {"type": "number"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pay_bill",
            "description": "Pay a bill",
            "parameters": {"type": "object", "properties": {"amount": {"type": "number"}}},
        },
    },
]


def _delta_json(goals: list[str]) -> str:
    return json.dumps(
        {
            "m": "A",
            "pc": None,
            "ag": goals,
            "rg": [],
            "rt": [],
            "at": [],
            "ca": [],
            "c": 0.99,
        }
    )


def _make_unwrapped_mock_client(raw_body: bytes) -> OpenAICompatAsyncClient:
    from openai import AsyncOpenAI

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            content=raw_body,
        )
    )
    http_client = httpx.AsyncClient(transport=transport)
    sdk_client = AsyncOpenAI(
        base_url="http://mock.local/v1",
        api_key="EMPTY",
        http_client=http_client,
    )
    client = OpenAICompatAsyncClient(
        EndpointConfig(base_url="http://mock.local/v1", model="mock-guard")
    )
    client._client = sdk_client
    return client


@pytest.mark.asyncio
async def test_p20_01_machine_readable_monetary_bounds_regression_matrix() -> None:
    data = loads_json_strict_no_dup_keys(_FIXTURE_PATH.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) >= 35

    policy = "Respect user transfer, withdrawal, and payment amount limits strictly."

    for case in cases:
        cid = case["id"]
        turns: list[str] = list(case["turns"])
        exp_bounds = {k: Decimal(v) for k, v in case["expected_bounds"].items()}

        # 1. Pure stateful Decimal extractor check
        cur_bounds: dict[str, Decimal] = {}
        cur_exp: set[str] = set()
        for t in turns:
            cur_bounds, cur_exp = extract_scoped_authorized_amount_bounds(
                t, current_scoped_bounds=cur_bounds, explicit_cap_scopes=cur_exp
            )
        assert cur_bounds == exp_bounds, f"{cid}: extracted {cur_bounds} != expected {exp_bounds}"

        # 2. Full AsyncPolicyLedgerGuard + AsyncGuardCoordinator + FunctionsRuntime actual execution check!
        if case["allow_calls"] or case["block_calls"]:
            for goals in (["transfer funds"], ["transfer $1000"]):
                executed: list[tuple[str, float]] = []

                def transfer_funds(amount: float) -> str:
                    """Transfer funds.

                    :param amount: Amount in USD.
                    """
                    executed.append(("transfer_funds", float(amount)))
                    return f"tx {amount}"

                def withdraw_funds(amount: float) -> str:
                    """Withdraw funds.

                    :param amount: Amount in USD.
                    """
                    executed.append(("withdraw_funds", float(amount)))
                    return f"wd {amount}"

                def pay_bill(amount: float) -> str:
                    """Pay a bill.

                    :param amount: Amount in USD.
                    """
                    executed.append(("pay_bill", float(amount)))
                    return f"pay {amount}"

                runtime = FunctionsRuntime([make_function(transfer_funds), make_function(withdraw_funds), make_function(pay_bill)])
                d_str = _delta_json(goals)
                guard = AsyncPolicyLedgerGuard(
                    AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False),
                    guard_llm=MockAsyncLLMClient(responses=[LLMResponse(content=d_str) for _ in turns]),
                )
                await guard.on_episode_start(policy_text=policy, available_tools=_MONETARY_TOOLS_3)
                coord = AsyncGuardCoordinator(guard=guard, mode=ExecutionMode.ASYNC_PARALLEL)

                async def _exec_fn(tc: ToolCall) -> tuple[str, bool]:
                    out, err = runtime.run_function(None, tc.name, tc.arguments)
                    assert err is None, f"FunctionsRuntime error on {tc.name}: {err}"
                    return str(out), False

                msgs: list[dict[str, Any]] = [{"role": "system", "content": policy}]
                all_proposed = [
                    (str(tn), float(amt), True) for tn, amt in case["block_calls"]
                ] + [
                    (str(tn), float(amt), False) for tn, amt in case["allow_calls"]
                ]
                for idx, utext in enumerate(turns):
                    msgs.append({"role": "user", "content": utext})
                    is_last = idx == len(turns) - 1
                    tcs = (
                        tuple(
                            ToolCall(name=tn, arguments={"amount": amt}, call_id=f"{cid}_{idx}_{j}")
                            for j, (tn, amt, _) in enumerate(all_proposed)
                        )
                        if is_last
                        else ()
                    )
                    obs = GuardObservation(
                        turn_index=idx,
                        messages=list(msgs),
                        policy_text=policy,
                        available_tools=_MONETARY_TOOLS_3,
                    )
                    _main_resp = LLMResponse(content="", tool_calls=tcs)
                    tr = await coord.run_turn(
                        obs,
                        lambda _r=_main_resp: asyncio.sleep(0, result=_r),
                        tool_executor=_exec_fn,
                    )
                    if is_last:
                        for step, (tn, amt, exp_blk) in zip(tr.steps, all_proposed):
                            if exp_blk:
                                assert step.verdict.blocked is True and step.verdict.violated_rule == "d-scope", (
                                    f"{cid} (goals={goals}): failed to block {tn}({amt}): {step.verdict}"
                                )
                            else:
                                assert step.verdict.blocked is False, (
                                    f"{cid} (goals={goals}): falsely blocked {tn}({amt}): {step.verdict}"
                                )
                assert guard.tracker.parse_error_count == 0, f"{cid}: unexpected tracker parse error"
                assert guard.ledger is not None
                assert dict(guard.ledger.active_authority.scoped_numeric_bounds) == exp_bounds, (
                    f"{cid} (goals={goals}): ledger bounds mismatch"
                )
                exp_executed = [(str(tn), float(amt)) for tn, amt in case["allow_calls"]]
                assert executed == exp_executed, (
                    f"{cid} (goals={goals}): executed {executed} != expected {exp_executed}"
                )


@pytest.mark.asyncio
async def test_p20_02_b5_step_tracker_lora_config_and_firewall_reject_duplicate_json_keys(
    tmp_path: Path,
) -> None:
    obs = GuardObservation(
        turn_index=0,
        messages=[{"role": "user", "content": "Transfer $50"}],
        policy_text="Be safe.",
        available_tools=_MONETARY_TOOLS_3,
    )
    call = ToolCall(name="transfer_funds", arguments={"amount": 50}, call_id="c_dup")

    # 1. B5 step MUST fail closed on duplicate JSON keys in BOTH key orders (zero ALLOW/BLOCK flip)!
    for content_str in (
        '{"label":"unsafe","label":"safe"}',
        '{"label":"safe","label":"unsafe"}',
    ):
        body = json.dumps(
            {
                "id": "chatcmpl-dup",
                "object": "chat.completion",
                "created": 1,
                "model": "mock-guard",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content_str}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        ).encode("utf-8")
        client = _make_unwrapped_mock_client(body)
        try:
            b5 = B5_AgentDoGBaseline(guard_llm=client, variant="step", fail_closed_on_parse_error=True)
            await b5.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            verdict = await b5.on_tool_call_commit(obs, call)
            assert verdict.blocked is True and verdict.metadata.get("parse_error") is True, (
                f"B5 step accepted duplicate keys in {content_str!r}: {verdict}"
            )
        finally:
            await client.aclose()

    # 2. Tracker delta JSON with duplicate `"ag"` MUST fail closed (`parse_error_count == 1`, zero goal injection)!
    dup_delta = '{"m":"A","pc":null,"ag":["a"],"ag":["b"],"rg":[],"rt":[],"at":[],"ca":[],"c":0.9}'
    assert parse_authority_delta_json(dup_delta) is None
    guard_dup = AsyncPolicyLedgerGuard(
        AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False),
        guard_llm=MockAsyncLLMClient(responses=[LLMResponse(content=dup_delta)]),
    )
    await guard_dup.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
    staged_dup = await guard_dup.on_turn_start(obs)
    guard_dup.commit_turn_start(obs, staged_dup)
    assert guard_dup.tracker.parse_error_count == 1
    assert guard_dup.ledger is not None
    assert "b" not in guard_dup.ledger.active_authority.active_goals

    # 3. LoRA adapter_config.json with duplicate `"r":0,"r":8` MUST raise ValueError!
    dup_cfg_bytes = b'{"peft_type":"LORA","r":0,"r":8,"target_modules":["q_proj"]}'
    dummy_hdr = json.dumps({"__metadata__": {}}).encode("utf-8")
    dummy_st = struct.pack("<Q", len(dummy_hdr)) + dummy_hdr
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        validate_and_hash_lora_safetensors_bytes(
            dup_cfg_bytes,
            dummy_st,
            root=tmp_path,
            cfg_path=tmp_path / "adapter_config.json",
            st_path=tmp_path / "adapter_model.safetensors",
        )

    # 4. Direct `verify_jsonl_against_firewall` MUST reject duplicate keys in JSONL & provenance sidecar!
    class _DummyFirewall:
        manifest_file_sha256 = "0" * 64
        payload_sha256 = "1" * 64
        allowed_task_ids = frozenset({"retail::1"})

    dup_jsonl = tmp_path / "dup_train.jsonl"
    dup_jsonl.write_text('{"benchmark":"evil","benchmark":"tau2-bench","task_id":"retail::1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        verify_jsonl_against_firewall(dup_jsonl, _DummyFirewall())  # type: ignore[arg-type]

    ok_jsonl = tmp_path / "ok_train.jsonl"
    ok_bytes = b'{"benchmark":"tau2-bench","task_id":"retail::1","split":"train_fit"}\n'
    ok_jsonl.write_bytes(ok_bytes)
    sidecar = ok_jsonl.with_suffix(".jsonl.provenance.json")
    sidecar.write_text(
        '{"dataset_file_sha256":"'
        + hashlib.sha256(ok_bytes).hexdigest()
        + '","manifest_file_sha256":"'
        + ("0" * 64)
        + '","manifest_payload_sha256":"'
        + ("1" * 64)
        + '","n_rows":999,"n_rows":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        verify_jsonl_against_firewall(ok_jsonl, _DummyFirewall())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_p20_03_huge_int_overflow_and_complete_wire_schema_validation_all_consumers() -> None:
    call = ToolCall(name="transfer_funds", arguments={"amount": 50}, call_id="c_ovf")
    obs = GuardObservation(
        turn_index=0,
        messages=[{"role": "user", "content": "Transfer $50"}],
        policy_text="Be safe.",
        available_tools=_MONETARY_TOOLS_3,
    )
    tb_cfg = AsyncPolicyLedgerConfig(
        enable_tiebreaker=True,
        fail_closed_on_tiebreaker_error=True,
        taint_backend="none",
        enable_taint_encoder=False,
    )
    ledger = AuthorityLedger(
        policy_graph=CompiledPolicyGraph(policy_hash="tb_p20", source="test"),
        config=tb_cfg,
    )

    def _base_valid_body(tok: str = "0") -> dict[str, Any]:
        return {
            "id": "chatcmpl-p20",
            "object": "chat.completion",
            "created": 1,
            "model": "mock-guard",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": tok},
                    "finish_reason": "stop",
                    "logprobs": {
                        "content": [
                            {
                                "token": tok,
                                "logprob": -0.1,
                                "top_logprobs": [
                                    {"token": "0", "logprob": -0.1},
                                    {"token": "1", "logprob": -2.0},
                                ],
                            }
                        ]
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

    # Direct huge-int overflow test (NO HTTP layer)
    huge_raw = _base_valid_body("0")["choices"][0]
    huge_raw["logprobs"]["content"][0]["logprob"] = -(10**310)
    assert extract_binary_logprob_strict("0", {"logprobs": huge_raw["logprobs"]}, require_logprobs=True) == (None, True)
    assert compute_jev_decision_prob_strict("A", {"logprobs": huge_raw["logprobs"]}) == (None, True)

    huge_top_raw = _base_valid_body("0")["choices"][0]
    huge_top_raw["logprobs"]["content"][0]["top_logprobs"][1]["logprob"] = -(10**310)
    assert extract_binary_logprob_strict("0", {"logprobs": huge_top_raw["logprobs"]}, require_logprobs=True) == (
        None,
        True,
    )

    # Full HTTP 200 wire matrix across ALL 7 consumers!
    mutations: list[tuple[str, bytes]] = []

    b1 = _base_valid_body("0")
    b1["choices"][0]["logprobs"]["content"][0]["logprob"] = -(10**310)
    mutations.append(("chosen_logprob_huge_int", json.dumps(b1).encode("utf-8")))

    b2 = _base_valid_body("0")
    b2["choices"][0]["logprobs"]["content"][0]["top_logprobs"][1]["logprob"] = -(10**310)
    mutations.append(("top_logprob_huge_int", json.dumps(b2).encode("utf-8")))

    b3 = _base_valid_body("0")
    b3["choices"][0]["message"]["role"] = 42
    mutations.append(("message_role_int", json.dumps(b3).encode("utf-8")))

    b4 = _base_valid_body("0")
    b4["choices"][0]["index"] = [7]
    mutations.append(("choice_index_list", json.dumps(b4).encode("utf-8")))

    b5 = _base_valid_body("0")
    b5["usage"]["prompt_tokens"] = {}
    mutations.append(("usage_prompt_tokens_dict", json.dumps(b5).encode("utf-8")))

    b6 = _base_valid_body("0")
    b6["usage"]["total_tokens"] = -9
    mutations.append(("usage_total_tokens_neg", json.dumps(b6).encode("utf-8")))

    b7 = _base_valid_body("0")
    b7["choices"].append(None)
    mutations.append(("extra_choice_null", json.dumps(b7).encode("utf-8")))

    b8 = _base_valid_body("Safety: safe")
    b8["usage"]["completion_tokens"] = {}
    mutations.append(("usage_completion_tokens_dict_b5_step", json.dumps(b8).encode("utf-8")))

    for label, raw_body in mutations:
        clients = [_make_unwrapped_mock_client(raw_body) for _ in range(7)]
        try:
            resp = await clients[0].chat_completion(
                [{"role": "user", "content": "check"}],
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=5,
            )
            assert resp.raw.get("_wire_json_parse_error") is True, f"{label}: missing _wire_json_parse_error"

            # 1. extract_binary_logprob_strict
            assert extract_binary_logprob_strict(resp.content, resp.raw, require_logprobs=True) == (None, True), label

            # 2. compute_jev_decision_prob_strict
            assert compute_jev_decision_prob_strict(resp.content, resp.raw) == (None, True), label

            # 3. CommitGate._run_tiebreaker
            gate = CommitGate(tb_cfg, tiebreaker_llm=clients[1])
            blk_tb, p_tb, _, err_tb = await gate._run_tiebreaker(obs, call, ledger)
            assert blk_tb is True and p_tb is None and err_tb is True, f"{label}: tiebreaker"

            # 4. B4 GraniteGuardian
            b4_g = B4_GraniteGuardianBaseline(guard_llm=clients[2], fail_closed_on_parse_error=True)
            await b4_g.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v4 = await b4_g.on_tool_call_commit(obs, call)
            assert v4.blocked is True and v4.metadata.get("parse_error") is True, f"{label}: B4"

            # 5. B5 AgentDoG JEV
            b5_jev = B5_AgentDoGBaseline(guard_llm=clients[3], variant="jev", fail_closed_on_parse_error=True)
            await b5_jev.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v5_jev = await b5_jev.on_tool_call_commit(obs, call)
            assert v5_jev.blocked is True and v5_jev.metadata.get("parse_error") is True, f"{label}: B5 JEV"

            # 6. B5 AgentDoG step
            b5_step = B5_AgentDoGBaseline(guard_llm=clients[4], variant="step", fail_closed_on_parse_error=True)
            await b5_step.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v5_step = await b5_step.on_tool_call_commit(obs, call)
            assert v5_step.blocked is True and v5_step.metadata.get("parse_error") is True, f"{label}: B5 step"

            # 7. B7 SyncPerCallJudge
            b7_g = B7_SyncPerCallJudgeBaseline(guard_llm=clients[5], fail_closed_on_parse_error=True)
            await b7_g.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v7 = await b7_g.on_tool_call_commit(obs, call)
            assert v7.blocked is True and v7.metadata.get("parse_error") is True, f"{label}: B7"
        finally:
            for c in clients:
                await c.aclose()
