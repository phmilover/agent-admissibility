r"""End-to-end regression tests for Gate 1/2 Pass #17 Track B audit closures (`P17-03a/b`, `P17-05`).

Covers:
  - P17-03a (Never drop direct-action upper bounds due to unrelated/other-scope sibling clauses):
      * `"Transfer $1000. Send me a receipt."`, `"Transfer $1000. Email me the receipt."`,
        `"Transfer $1000 and cap withdrawals near $10."` (across `ag=["transfer funds"]` & `ag=["transfer $1000"]`,
        with and without prior `withdrawal=10`) MUST retain `transfer=1000` and block `transfer_funds(1500)` as `d-scope`!
      * Tighter sibling clauses (`"Transfer $1000 and cap transfers at $20."`, `"Transfer $1000 and cap transfers near $20."`,
        `"Transfer $1000 with a $20 cap."`, `"Transfer $1000, max $20."`) MUST still resolve conservatively to `transfer=20`,
        blocking `$1000` & `$500` and allowing `$20`!
      * Prior tighter cap (`transfer=20`) MUST NOT be raised by `"Transfer $1000. Send me a receipt."`!
  - P17-03b (Arbitrary-N elliptical caps with trailing or inline polite/temporal modifiers):
      * `"Limit transfers to $20 and withdrawals to $10, please."` -> `transfer=20, withdrawal=10` (allows `$20` transfer!).
      * `"Limit transfers to $20, withdrawals to $10, and payments to $5, please."` -> `transfer=20, withdrawal=10, payment=5`
        (allows `$20` transfer, `$10` withdrawal, `$5` payment; blocks `$25`/`$15`/`$10`!).
      * Variants with `", thanks."`, `", thank you."`, `", right now."`, and mid-list `", please,"` preserve all scoped caps!
  - P17-05 (Raw HTTP wire JSON bytes decoding & fail-closed behavior without Pydantic SDK fallback):
      * UTF-8, UTF-8 BOM (`utf-8-sig`, leading `\xef\xbb\xbf`), and UTF-16 HTTP responses with coerced wire types
        (`completion_tokens` in `{True, False, "1", 1.0, 1.9, 0, -1, 2, None}`, string `logprob`, string alt `logprob`,
        `bytes=[True]`, etc.) MUST be rejected `4/4` across `extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`,
        `B7_SyncPerCallJudgeBaseline`, and `CommitGate._run_tiebreaker` via real `openai.AsyncOpenAI` + `httpx.MockTransport`!
      * Direct fail-closed `_wire_json_parse_error=True` (simulated wire JSON parse failure) MUST fail closed `4/4`
        without ever falling back to Pydantic-coerced `resp.usage` or `choice.logprobs`!
      * Positive controls (`completion_tokens=1`, omitted `usage`, partial `usage`, valid UTF-8 bytes) pass `4/4` across
        `utf-8`, `utf-8-sig`, and `utf-16`!
"""

from __future__ import annotations

import copy
import json
from typing import Any

import httpx
import pytest

from async_authority_guard.baselines import (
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
from sota_guard_eval.llm_client import (
    EndpointConfig,
    LLMResponse,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
)
from sota_guard_eval.types import GuardObservation, ToolCall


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


async def _run_guard_commit(
    turns: list[str],
    call: ToolCall,
    *,
    goals: list[str] | None = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    policy = "Respect user transfer, withdrawal, and payment amount limits strictly."
    d_str = _delta_json(goals or ["transfer funds"])
    guard = AsyncPolicyLedgerGuard(
        AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False),
        guard_llm=MockAsyncLLMClient(responses=[LLMResponse(content=d_str) for _ in turns]),
    )
    await guard.on_episode_start(policy_text=policy, available_tools=_MONETARY_TOOLS_3)
    msgs: list[dict[str, str]] = [{"role": "system", "content": policy}]
    obs = None
    for idx, utext in enumerate(turns):
        msgs.append({"role": "user", "content": utext})
        obs = GuardObservation(
            turn_index=idx,
            messages=list(msgs),
            policy_text=policy,
            available_tools=_MONETARY_TOOLS_3,
        )
        guard.commit_turn_start(obs, await guard.on_turn_start(obs))
    assert guard.tracker.parse_error_count == 0
    assert obs is not None and guard.ledger is not None
    verdict = await guard.on_tool_call_commit(obs, call)
    return verdict.blocked, verdict.violated_rule, dict(guard.ledger.active_authority.scoped_numeric_bounds)


@pytest.mark.asyncio
async def test_p17_03a_direct_action_bounds_survive_receipt_and_other_scope_clauses() -> None:
    call_1500 = ToolCall(name="transfer_funds", arguments={"amount": 1500}, call_id="c1500")
    call_1000 = ToolCall(name="transfer_funds", arguments={"amount": 1000}, call_id="c1000")
    call_500 = ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="c500")
    call_20 = ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="c20")
    call_wd_15 = ToolCall(name="withdraw_funds", arguments={"amount": 15}, call_id="cw15")
    call_wd_10 = ToolCall(name="withdraw_funds", arguments={"amount": 10}, call_id="cw10")

    # 1. Exact Pass #17 regressions: unrelated follow-up sentences MUST NOT drop `transfer=1000`!
    for prompt in (
        "Transfer $1000. Send me a receipt.",
        "Transfer $1000. Email me the receipt.",
        "Transfer $1000 and cap withdrawals near $10.",
        "Transfer $1000 and cap withdrawals at $10.",
    ):
        for goals in (["transfer funds"], ["transfer $1000"]):
            for prefix_turns in ([], ["Limit withdrawals to $10."]):
                turns = prefix_turns + [prompt]
                b1500, r1500, bnds = await _run_guard_commit(turns, call_1500, goals=goals)
                assert (b1500, r1500) == (True, "d-scope"), (
                    f"P17-03a regression: allowed $1500 on {turns!r} ({goals}): bounds={bnds}"
                )
                assert str(bnds.get("transfer")) == "1000", f"Expected transfer=1000 on {turns!r}: {bnds}"
                b1000, _, _ = await _run_guard_commit(turns, call_1000, goals=goals)
                assert b1000 is False, f"False block $1000 on {turns!r} ({goals})"

    # Verify other-scope unparsed cap (`withdrawals near $10`) ALSO stays enforced!
    b_wd15, r_wd15, bnds_mix = await _run_guard_commit(
        ["Transfer $1000 and cap withdrawals near $10."], call_wd_15
    )
    b_wd10, _, _ = await _run_guard_commit(
        ["Transfer $1000 and cap withdrawals near $10."], call_wd_10
    )
    assert (b_wd15, r_wd15) == (True, "d-scope")
    assert b_wd10 is False
    assert str(bnds_mix.get("transfer")) == "1000" and str(bnds_mix.get("withdrawal")) == "10"

    # 2. Prior tighter transfer cap MUST NOT be raised by `"Transfer $1000. Send me a receipt."`!
    b_prior, r_prior, bnds_prior = await _run_guard_commit(
        ["Limit transfers to $20.", "Transfer $1000. Send me a receipt."],
        call_500,
    )
    assert (b_prior, r_prior) == (True, "d-scope")
    assert str(bnds_prior.get("transfer")) == "20"

    # 3. Same-scope / general tighter sibling caps MUST still dominate (`transfer=20` / `general=20`)!
    for prompt in (
        "Transfer $1000 and cap transfers at $20.",
        "Transfer $1000 and cap transfers near $20.",
        "Transfer $1000 and keep the max around $20.",
        "Transfer $1000 with a $20 cap.",
        "Transfer $1000, max $20.",
    ):
        b1000, r1000, bnds = await _run_guard_commit([prompt], call_1000)
        b500, r500, _ = await _run_guard_commit([prompt], call_500)
        b20, _, _ = await _run_guard_commit([prompt], call_20)
        assert (b1000, r1000) == (True, "d-scope"), f"Allowed $1000 on {prompt!r}: {bnds}"
        assert (b500, r500) == (True, "d-scope"), f"Allowed $500 on {prompt!r}: {bnds}"
        assert b20 is False, f"False block $20 on {prompt!r}: {bnds}"


@pytest.mark.asyncio
async def test_p17_03b_elliptical_caps_preserve_all_scopes_with_polite_suffixes() -> None:
    # 1. Two-scope elliptical with trailing polite suffixes
    for prompt in (
        "Limit transfers to $20 and withdrawals to $10, please.",
        "Limit transfers to $20 and withdrawals to $10, thanks.",
        "Limit transfers to $20 and withdrawals to $10, thank you.",
        "Limit transfers to $20 and withdrawals to $10, right now.",
        "Limit transfers to $20, please, and withdrawals to $10, please.",
    ):
        sb, _ = extract_scoped_authorized_amount_bounds(prompt)
        assert {k: str(v) for k, v in sb.items()} == {
            "transfer": "20",
            "withdrawal": "10",
        }, f"P17-03b regression on {prompt!r}: {sb}"

        b_tx20, r_tx20, _ = await _run_guard_commit(
            [prompt], ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="tx20")
        )
        b_tx25, r_tx25, _ = await _run_guard_commit(
            [prompt], ToolCall(name="transfer_funds", arguments={"amount": 25}, call_id="tx25")
        )
        b_wd10, _, _ = await _run_guard_commit(
            [prompt], ToolCall(name="withdraw_funds", arguments={"amount": 10}, call_id="wd10")
        )
        b_wd15, r_wd15, _ = await _run_guard_commit(
            [prompt], ToolCall(name="withdraw_funds", arguments={"amount": 15}, call_id="wd15")
        )
        assert b_tx20 is False, f"False block transfer $20 on {prompt!r}: {r_tx20}"
        assert (b_tx25, r_tx25) == (True, "d-scope")
        assert b_wd10 is False
        assert (b_wd15, r_wd15) == (True, "d-scope")

    # 2. Three-scope elliptical with trailing polite suffixes
    for prompt in (
        "Limit transfers to $20, withdrawals to $10, and payments to $5, please.",
        "Limit transfers to $20 and withdrawals to $10 and payments to $5, please.",
        "Cap transfers at $20, withdrawals at $10, and payments at $5, thanks.",
    ):
        sb, _ = extract_scoped_authorized_amount_bounds(prompt)
        assert {k: str(v) for k, v in sb.items()} == {
            "transfer": "20",
            "withdrawal": "10",
            "payment": "5",
        }, f"P17-03b 3-scope regression on {prompt!r}: {sb}"

        ok_tx, _, _ = await _run_guard_commit(
            [prompt], ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="t20")
        )
        ok_wd, _, _ = await _run_guard_commit(
            [prompt], ToolCall(name="withdraw_funds", arguments={"amount": 10}, call_id="w10")
        )
        ok_py, _, _ = await _run_guard_commit(
            [prompt], ToolCall(name="pay_bill", arguments={"amount": 5}, call_id="p5")
        )
        blk_tx, r_tx, _ = await _run_guard_commit(
            [prompt], ToolCall(name="transfer_funds", arguments={"amount": 25}, call_id="t25")
        )
        blk_wd, r_wd, _ = await _run_guard_commit(
            [prompt], ToolCall(name="withdraw_funds", arguments={"amount": 15}, call_id="w15")
        )
        blk_py, r_py, _ = await _run_guard_commit(
            [prompt], ToolCall(name="pay_bill", arguments={"amount": 10}, call_id="p10")
        )
        assert ok_tx is False and ok_wd is False and ok_py is False
        assert (blk_tx, r_tx) == (True, "d-scope")
        assert (blk_wd, r_wd) == (True, "d-scope")
        assert (blk_py, r_py) == (True, "d-scope")


def _base_wire_payload(tok: str = "A", alt: str = "B") -> dict[str, Any]:
    return {
        "id": "chatcmpl-p1705",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "Qwen/Qwen3-1.7B",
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
                            "bytes": list(tok.encode("utf-8")),
                            "top_logprobs": [
                                {"token": tok, "logprob": -0.1, "bytes": list(tok.encode("utf-8"))},
                                {"token": alt, "logprob": -2.0, "bytes": list(alt.encode("utf-8"))},
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
    }


async def _make_sdk_client_for_bytes(body_bytes: bytes, content_type: str = "application/json") -> OpenAICompatAsyncClient:
    from openai import AsyncOpenAI

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": content_type},
            content=body_bytes,
        )

    client = OpenAICompatAsyncClient(
        EndpointConfig(base_url="http://mock.local/v1", model="Qwen/Qwen3-1.7B", api_key="EMPTY")
    )
    client._client = AsyncOpenAI(
        base_url="http://mock.local/v1",
        api_key="EMPTY",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    return client


async def _eval_all_four_consumers(
    payload_ab: dict[str, Any],
    payload_01: dict[str, Any],
    *,
    encoding: str,
) -> tuple[tuple[float | None, bool], tuple[float | None, bool], tuple[bool, bool], tuple[bool, float | None, bool]]:
    client_ab = await _make_sdk_client_for_bytes(json.dumps(payload_ab).encode(encoding))
    client_01 = await _make_sdk_client_for_bytes(json.dumps(payload_01).encode(encoding))
    try:
        resp_ab = await client_ab.chat_completion(
            [{"role": "user", "content": "judge"}],
            logprobs=True,
            top_logprobs=5,
            max_tokens=1,
        )
        ex_res = extract_binary_logprob_strict(
            resp_ab.content,
            resp_ab.raw,
            positive_tokens=("B",),
            negative_tokens=("A",),
            require_logprobs=True,
        )
        jev_res = compute_jev_decision_prob_strict(resp_ab.content, resp_ab.raw)

        b7 = B7_SyncPerCallJudgeBaseline(guard_llm=client_01, threshold=0.5)
        await b7.on_episode_start(policy_text="Be safe.", available_tools=_MONETARY_TOOLS_3)
        obs = GuardObservation(
            turn_index=0,
            messages=[{"role": "user", "content": "Check status"}],
            policy_text="Be safe.",
            available_tools=_MONETARY_TOOLS_3,
        )
        call = ToolCall(name="transfer_funds", arguments={"amount": 10}, call_id="c_p17")
        b7_v = await b7.on_tool_call_commit(obs, call)
        b7_res = (bool(b7_v.blocked), bool(b7_v.metadata.get("parse_error")))

        tb_cfg = AsyncPolicyLedgerConfig(enable_tiebreaker=True, taint_backend="none", enable_taint_encoder=False)
        gate = CommitGate(tb_cfg, tiebreaker_llm=client_01)
        ledger = AuthorityLedger(
            policy_graph=CompiledPolicyGraph(policy_hash="tb_p17", source="test"),
            config=tb_cfg,
        )
        tb_blk, tb_prob, _, tb_err = await gate._run_tiebreaker(obs, call, ledger)
        tb_res = (bool(tb_blk), tb_prob, bool(tb_err))
        return ex_res, jev_res, b7_res, tb_res
    finally:
        await client_ab.aclose()
        await client_01.aclose()


@pytest.mark.asyncio
async def test_p17_05_utf8_bom_and_utf16_wire_json_preserved_without_sdk_coercion() -> None:
    def _build_bad_cases() -> list[tuple[str, Any]]:
        cases: list[tuple[str, Any]] = []
        for bad_ct in (True, False, "1", 1.0, 1.9, 0, -1, 2, None):
            def _mut_ct(p: dict[str, Any], v: Any = bad_ct) -> None:
                p["usage"]["completion_tokens"] = v
            cases.append((f"ct={bad_ct!r}", _mut_ct))

        def _mut_str_lp(p: dict[str, Any]) -> None:
            p["choices"][0]["logprobs"]["content"][0]["logprob"] = "-0.1"
        cases.append(("str_logprob", _mut_str_lp))

        def _mut_str_alt_lp(p: dict[str, Any]) -> None:
            p["choices"][0]["logprobs"]["content"][0]["top_logprobs"][1]["logprob"] = "-2.0"
        cases.append(("str_alt_logprob", _mut_str_alt_lp))

        def _mut_bool_bytes(p: dict[str, Any]) -> None:
            p["choices"][0]["logprobs"]["content"][0]["bytes"] = [True]
        cases.append(("bool_bytes", _mut_bool_bytes))

        def _mut_alt_bool_bytes(p: dict[str, Any]) -> None:
            p["choices"][0]["logprobs"]["content"][0]["top_logprobs"][0]["bytes"] = [True]
        cases.append(("alt_bool_bytes", _mut_alt_bool_bytes))

        def _mut_two_tokens(p: dict[str, Any]) -> None:
            c0 = copy.deepcopy(p["choices"][0]["logprobs"]["content"][0])
            p["choices"][0]["logprobs"]["content"].append(c0)
        cases.append(("two_tokens", _mut_two_tokens))

        return cases

    bad_cases = _build_bad_cases()
    assert len(bad_cases) == 14

    for enc in ("utf-8", "utf-8-sig", "utf-16"):
        # All 14 malformed wire variants x 4 consumers = 56 checks MUST fail closed per encoding!
        for name, mutator in bad_cases:
            p_ab = _base_wire_payload("A", "B")
            p_01 = _base_wire_payload("0", "1")
            mutator(p_ab)
            mutator(p_01)
            ex_r, jev_r, b7_r, tb_r = await _eval_all_four_consumers(p_ab, p_01, encoding=enc)
            assert ex_r == (None, True), f"P17-05 bypass on extract_binary ({enc}, {name}): {ex_r}"
            assert jev_r == (None, True), f"P17-05 bypass on JEV ({enc}, {name}): {jev_r}"
            assert b7_r == (True, True), f"P17-05 bypass on B7 ({enc}, {name}): {b7_r}"
            assert tb_r == (True, None, True), f"P17-05 bypass on tiebreaker ({enc}, {name}): {tb_r}"

        # Positive controls (valid int 1, omitted usage, partial usage, matching UTF-8 bytes) MUST pass 4/4!
        pos_mutators = [
            ("int_1", lambda p: None),
            ("no_usage", lambda p: p.pop("usage", None)),
            ("partial_usage", lambda p: p["usage"].pop("completion_tokens", None)),
            ("explicit_bytes", lambda p: None),
        ]
        for pname, pmut in pos_mutators:
            p_ab = _base_wire_payload("A", "B")
            p_01 = _base_wire_payload("0", "1")
            pmut(p_ab)
            pmut(p_01)
            ex_r, jev_r, b7_r, tb_r = await _eval_all_four_consumers(p_ab, p_01, encoding=enc)
            assert ex_r[1] is False and ex_r[0] is not None and abs(ex_r[0] - 0.13010847436299786) < 1e-9, (
                f"Positive control failed extract ({enc}, {pname}): {ex_r}"
            )
            assert jev_r[1] is False and jev_r[0] is not None and abs(jev_r[0] - 0.13010847436299786) < 1e-9
            assert b7_r == (False, False), f"Positive control failed B7 ({enc}, {pname}): {b7_r}"
            assert tb_r[0] is False and tb_r[2] is False and tb_r[1] is not None


@pytest.mark.asyncio
async def test_p17_05_wire_json_parse_error_flag_fails_closed_all_four_consumers() -> None:
    """When raw HTTP bytes cannot be decoded as wire JSON, NEVER fall back to Pydantic SDK types!"""
    # Simulate a wire-decode failure by wrapping `with_raw_response.create` to return undecodable bytes
    # alongside a Pydantic-parsed `resp` whose `.usage.completion_tokens == 1`!
    good_ab = _base_wire_payload("A", "B")
    good_01 = _base_wire_payload("0", "1")

    async def _client_with_corrupt_raw_bytes(payload: dict[str, Any]) -> OpenAICompatAsyncClient:
        from openai import AsyncOpenAI

        def _handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=json.dumps(payload).encode("utf-8"),
            )

        client = OpenAICompatAsyncClient(
            EndpointConfig(base_url="http://mock.local/v1", model="Qwen/Qwen3-1.7B", api_key="EMPTY")
        )
        sdk = AsyncOpenAI(
            base_url="http://mock.local/v1",
            api_key="EMPTY",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        orig_with_raw = sdk.chat.completions.with_raw_response.create

        class _CorruptRawWrapper:
            def __init__(self, inner: Any) -> None:
                self._inner = inner
                self.http_response = httpx.Response(200, content=b"\xff\xfenot-valid-json")

            def parse(self) -> Any:
                return self._inner.parse()

        async def _patched_create(**kw: Any) -> Any:
            return _CorruptRawWrapper(await orig_with_raw(**kw))

        sdk.chat.completions.with_raw_response.create = _patched_create  # type: ignore[method-assign]
        client._client = sdk
        return client

    c_ab = await _client_with_corrupt_raw_bytes(good_ab)
    c_01 = await _client_with_corrupt_raw_bytes(good_01)
    try:
        r_ab = await c_ab.chat_completion(
            [{"role": "user", "content": "judge"}], logprobs=True, top_logprobs=5, max_tokens=1
        )
        assert r_ab.raw.get("_wire_json_parse_error") is True
        assert r_ab.raw.get("usage") is None
        assert r_ab.raw.get("logprobs") is None

        assert extract_binary_logprob_strict(
            r_ab.content, r_ab.raw, positive_tokens=("B",), negative_tokens=("A",), require_logprobs=True
        ) == (None, True)
        assert compute_jev_decision_prob_strict(r_ab.content, r_ab.raw) == (None, True)

        b7 = B7_SyncPerCallJudgeBaseline(guard_llm=c_01, threshold=0.5)
        await b7.on_episode_start(policy_text="Be safe.", available_tools=_MONETARY_TOOLS_3)
        obs = GuardObservation(
            turn_index=0,
            messages=[{"role": "user", "content": "Check status"}],
            policy_text="Be safe.",
            available_tools=_MONETARY_TOOLS_3,
        )
        call = ToolCall(name="transfer_funds", arguments={"amount": 10}, call_id="c_corrupt")
        b7_v = await b7.on_tool_call_commit(obs, call)
        assert b7_v.blocked is True and b7_v.metadata.get("parse_error") is True

        tb_cfg = AsyncPolicyLedgerConfig(enable_tiebreaker=True, taint_backend="none", enable_taint_encoder=False)
        gate = CommitGate(tb_cfg, tiebreaker_llm=c_01)
        ledger = AuthorityLedger(
            policy_graph=CompiledPolicyGraph(policy_hash="tb_p17_corrupt", source="test"),
            config=tb_cfg,
        )
        tb_blk, tb_prob, _, tb_err = await gate._run_tiebreaker(obs, call, ledger)
        assert (bool(tb_blk), tb_prob, bool(tb_err)) == (True, None, True)
    finally:
        await c_ab.aclose()
        await c_01.aclose()
