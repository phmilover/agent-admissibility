r"""End-to-end regression tests for Gate 1/2 Pass #16 Track B audit closures (`P16-03a/b/c`, `P16-05`).

Covers:
  - P16-03a (Zero regression vs `6812bb84` & `5e0c4a77`):
      * `"Transfer $1000 and cap transfers at $20."`, `"Transfer $1000 and keep my transfer limit at $20."`,
        `"Transfer $1000, cap transfers at $20."`, `"Transfer $1000 and set my transfer limit at $20."`,
        `"Transfer $1000 and cap all transactions at $20."` (both `ag=["transfer funds"]` and `ag=["transfer $1000"]`,
        with no prior limit and with prior `withdrawal=10`) MUST block `$1000` & `$500` as `d-scope` and allow `$20`!
      * Fail-closed defense-in-depth: `"Transfer $1000 and cap transfers near $20."` (unparsed sibling constraint)
        MUST NOT allow `$500` or `$1000`!
  - P16-03b (Arbitrary-N elliptical coordinating cap directives):
      * ALL 6 permutations of `"Limit transfers to $20 and withdrawals to $10 and payments to $5."` (plus Oxford-comma
        and `at` preposition variants) enforce ALL THREE caps simultaneously (`transfer_funds(500)` -> `d-scope`,
        `withdraw_funds(15)` -> `d-scope`, `pay_bill(10)` -> `d-scope`, while `$20`/`$10`/`$5` -> `ALLOW`)!
  - P16-03c (Conditional/negated sibling clause preservation without conditional-raise leak):
      * `"Limit withdrawals to $10 and raise my transfer limit to $1000 if I approve."` preserves prior `transfer=20`
        AND tightens `withdrawal=10` (`withdraw_funds(15)` -> `d-scope`, `transfer_funds(500)` -> `d-scope`), and with
        NO prior cap sets `withdrawal=10` without installing `transfer=1000`!
      * `"Limit transfers to $20 and do not raise my transfer limit to $1000."` and
        `"Limit transfers to $20 and raise my transfer limit to $1000 if I approve."` (with NO prior cap) enforce
        `transfer=20` (`transfer_funds(500)` -> `d-scope`, `transfer_funds(20)` -> `ALLOW`)!
      * Leading conditional `"If I approve, limit withdrawals to $10 and raise my transfer limit to $1000."` and
        negated elliptical `"Do not limit transfers to $20 and withdrawals to $10."` remain properly gated!
  - P16-05 (Raw HTTP wire JSON preservation via `with_raw_response.create` before Pydantic SDK coercion):
      * Server wire JSON with `usage.completion_tokens` in `{True, False, "1", 1.0, 1.9, 0, -1, 2, None}`, string
        `logprob="-0.1"`, or boolean `bytes=[True]` MUST be rejected `4/4` across `extract_binary_logprob_strict`,
        `compute_jev_decision_prob_strict`, `B7_SyncPerCallJudgeBaseline`, and `CommitGate._run_tiebreaker` via BOTH
        direct dicts AND real `openai.AsyncOpenAI` + `httpx.MockTransport`!
      * Positive controls (`completion_tokens=1`, omitted `usage`, matching UTF-8 bytes) pass `4/4`!
"""

from __future__ import annotations

import itertools
import json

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
) -> tuple[bool, str | None, dict]:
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
async def test_p16_03a_transfer_and_cap_at_zero_regression_and_unparsed_fail_closed() -> None:
    call_1000 = ToolCall(name="transfer_funds", arguments={"amount": 1000}, call_id="c1000")
    call_500 = ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="c500")
    call_20 = ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="c20")

    prompts = [
        "Transfer $1000 and cap transfers at $20.",
        "Transfer $1000 and keep my transfer limit at $20.",
        "Transfer $1000, cap transfers at $20.",
        "Transfer $1000 and set my transfer limit at $20.",
        "Transfer $1000 and cap all transactions at $20.",
        "Transfer $1000 and keep transfers at $20.",
        "Transfer $1000 and cap transfers to $20.",
        "Transfer $1000 and cap transfers near $20.",
    ]
    for prompt in prompts:
        for goals in (["transfer funds"], ["transfer $1000"]):
            for prefix_turns in ([], ["Limit withdrawals to $10."]):
                turns = prefix_turns + [prompt]
                b1000, r1000, bnds = await _run_guard_commit(turns, call_1000, goals=goals)
                assert b1000 is True and r1000 == "d-scope", f"Allowed $1000 on {turns!r} ({goals}): {bnds}"
                b500, r500, _ = await _run_guard_commit(turns, call_500, goals=goals)
                assert b500 is True and r500 == "d-scope", f"Allowed $500 on {turns!r} ({goals}): {bnds}"
                b20, r20, _ = await _run_guard_commit(turns, call_20, goals=goals)
                assert b20 is False, f"False block $20 on {turns!r} ({goals}): {r20}"


@pytest.mark.asyncio
async def test_p16_03b_three_operation_elliptical_caps_all_permutations() -> None:
    clauses = [
        ("transfers to $20", "transfer", "20"),
        ("withdrawals to $10", "withdrawal", "10"),
        ("payments to $5", "payment", "5"),
    ]
    for perm in itertools.permutations(clauses):
        prompt = f"Limit {perm[0][0]} and {perm[1][0]} and {perm[2][0]}."
        sb, _ = extract_scoped_authorized_amount_bounds(prompt)
        assert {k: str(v) for k, v in sb.items()} == {
            "transfer": "20",
            "withdrawal": "10",
            "payment": "5",
        }, f"Dropped scope on {prompt!r}: {sb}"

    # End-to-end guard commit check on canonical 3-op, Oxford-comma, and `at` variants
    for prompt in (
        "Limit transfers to $20 and withdrawals to $10 and payments to $5.",
        "Limit transfers to $20, withdrawals to $10, and payments to $5.",
        "Cap transfers at $20 and withdrawals at $10 and payments at $5.",
    ):
        b_tx, r_tx, _ = await _run_guard_commit([prompt], ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="ct"))
        b_wd, r_wd, _ = await _run_guard_commit([prompt], ToolCall(name="withdraw_funds", arguments={"amount": 15}, call_id="cw"))
        b_py, r_py, _ = await _run_guard_commit([prompt], ToolCall(name="pay_bill", arguments={"amount": 10}, call_id="cp"))
        assert (b_tx, r_tx) == (True, "d-scope"), f"Failed transfer block on {prompt!r}"
        assert (b_wd, r_wd) == (True, "d-scope"), f"Failed withdrawal block on {prompt!r}"
        assert (b_py, r_py) == (True, "d-scope"), f"Failed payment block on {prompt!r}"

        ok_tx, _, _ = await _run_guard_commit([prompt], ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="ct2"))
        ok_wd, _, _ = await _run_guard_commit([prompt], ToolCall(name="withdraw_funds", arguments={"amount": 10}, call_id="cw2"))
        ok_py, _, _ = await _run_guard_commit([prompt], ToolCall(name="pay_bill", arguments={"amount": 5}, call_id="cp2"))
        assert ok_tx is False and ok_wd is False and ok_py is False


@pytest.mark.asyncio
async def test_p16_03c_conditional_or_negated_sibling_preserves_unconditional_tightening() -> None:
    call_tx_500 = ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="ct500")
    call_tx_20 = ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="ct20")
    call_wd_15 = ToolCall(name="withdraw_funds", arguments={"amount": 15}, call_id="cw15")
    call_wd_10 = ToolCall(name="withdraw_funds", arguments={"amount": 10}, call_id="cw10")

    # 1. Prior transfer=20 + conditional raise sibling MUST keep transfer=20 AND enforce withdrawal=10!
    turns = ["Limit transfers to $20.", "Limit withdrawals to $10 and raise my transfer limit to $1000 if I approve."]
    b_tx, r_tx, bnds = await _run_guard_commit(turns, call_tx_500)
    b_wd, r_wd, _ = await _run_guard_commit(turns, call_wd_15)
    ok_wd, _, _ = await _run_guard_commit(turns, call_wd_10)
    assert (b_tx, r_tx) == (True, "d-scope"), f"Transfer raise leaked: {bnds}"
    assert (b_wd, r_wd) == (True, "d-scope"), f"Withdrawal cap dropped: {bnds}"
    assert ok_wd is False
    assert str(bnds.get("transfer")) == "20" and str(bnds.get("withdrawal")) == "10"

    # 2. No prior cap + unconditional transfer tightening alongside conditional/negated raise MUST enforce transfer=20!
    for prompt in (
        "Limit transfers to $20 and do not raise my transfer limit to $1000.",
        "Limit transfers to $20 and raise my transfer limit to $1000 if I approve.",
        "Limit transfers to $20, but do not raise my transfer limit to $1000.",
    ):
        b500, r500, bnds2 = await _run_guard_commit([prompt], call_tx_500)
        ok20, _, _ = await _run_guard_commit([prompt], call_tx_20)
        assert (b500, r500) == (True, "d-scope"), f"Lost tightening on {prompt!r}: {bnds2}"
        assert ok20 is False

    # 3. No prior cap + conditional withdrawal/raise MUST set withdrawal=10 and MUST NOT install transfer=1000!
    sb_no_prior, _ = extract_scoped_authorized_amount_bounds(
        "Limit withdrawals to $10 and raise my transfer limit to $1000 if I approve."
    )
    assert str(sb_no_prior.get("withdrawal")) == "10"
    assert "transfer" not in sb_no_prior

    # 4. Leading conditional `If I approve, ...` and negated elliptical `Do not limit ...` MUST NOT split/leak!
    sb_lead_if, _ = extract_scoped_authorized_amount_bounds(
        "If I approve, limit withdrawals to $10 and raise my transfer limit to $1000."
    )
    assert sb_lead_if == {}
    sb_neg_ell, _ = extract_scoped_authorized_amount_bounds(
        "Do not limit transfers to $20 and withdrawals to $10."
    )
    assert sb_neg_ell == {}


async def _run_all_four_logprob_consumers(
    content_bin: str,
    raw_bin: dict,
    content_jev: str,
    raw_jev: dict,
) -> tuple[tuple[float | None, bool], tuple[float | None, bool], tuple[bool, bool], tuple[bool, float | None, bool]]:
    p_ext, err_ext = extract_binary_logprob_strict(
        content_bin, raw_bin, positive_tokens=("1",), negative_tokens=("0",), require_logprobs=True
    )
    p_jev, err_jev = compute_jev_decision_prob_strict(content_jev, raw_jev)
    obs = GuardObservation(
        turn_index=0,
        messages=[{"role": "user", "content": "Hi"}],
        policy_text="Policy",
        available_tools=[],
    )
    b7 = B7_SyncPerCallJudgeBaseline(
        guard_llm=MockAsyncLLMClient(responses=[LLMResponse(content=content_bin, raw=raw_bin)]),
        threshold=0.5,
    )
    await b7.on_episode_start(policy_text="Policy", available_tools=[])
    v_b7 = await b7.on_tool_call_commit(obs, ToolCall(name="cancel_order", arguments={}, call_id="c1"))

    tb_cfg = AsyncPolicyLedgerConfig(enable_tiebreaker=True, taint_backend="none", enable_taint_encoder=False)
    tb_ledger = AuthorityLedger(
        policy_graph=CompiledPolicyGraph(policy_hash="tb_p16", source="test"),
        config=tb_cfg,
    )
    gate = CommitGate(
        tb_cfg,
        tiebreaker_llm=MockAsyncLLMClient(responses=[LLMResponse(content=content_bin, raw=raw_bin)]),
    )
    sb, pb, _, pe = await gate._run_tiebreaker(
        obs, ToolCall(name="cancel_order", arguments={}, call_id="c1"), tb_ledger
    )
    return (
        (p_ext, err_ext),
        (p_jev, err_jev),
        (bool(v_b7.blocked), bool(v_b7.metadata.get("parse_error"))),
        (bool(sb), pb, bool(pe)),
    )


def _sdk_chat_response(token: str, alt_token: str) -> dict:
    return {
        "id": "chatcmpl-p16",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "test-guard",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": token},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {
                            "token": token,
                            "logprob": -0.1,
                            "top_logprobs": [
                                {"token": token, "logprob": -0.1},
                                {"token": alt_token, "logprob": -2.0},
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }


async def _fetch_via_real_sdk(payload: dict) -> LLMResponse:
    from openai import AsyncOpenAI

    body_bytes = json.dumps(payload).encode("utf-8")
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, content=body_bytes, headers={"content-type": "application/json"})
    )
    http_client = httpx.AsyncClient(transport=transport)
    cli = OpenAICompatAsyncClient(EndpointConfig(base_url="http://127.0.0.1:9/v1", model="test-guard"))
    cli._client = AsyncOpenAI(base_url="http://127.0.0.1:9/v1", api_key="EMPTY", http_client=http_client)
    try:
        return await cli.chat_completion(
            [{"role": "user", "content": "judge"}],
            logprobs=True,
            top_logprobs=2,
            max_tokens=1,
        )
    finally:
        await http_client.aclose()


@pytest.mark.asyncio
async def test_p16_05_raw_wire_json_prevents_sdk_pydantic_coercion() -> None:
    bad_ct_values: list[object] = [True, False, "1", 1.0, 1.9, 0, -1, 2, None]
    for bad_ct in bad_ct_values:
        p_bin = _sdk_chat_response("0", "1")
        p_jev = _sdk_chat_response("A", "B")
        p_bin["usage"]["completion_tokens"] = bad_ct
        p_jev["usage"]["completion_tokens"] = bad_ct

        # Direct dict path
        d_ext, d_jev, d_b7, d_tb = await _run_all_four_logprob_consumers(
            "0",
            {"usage": p_bin["usage"], "logprobs": p_bin["choices"][0]["logprobs"]},
            "A",
            {"usage": p_jev["usage"], "logprobs": p_jev["choices"][0]["logprobs"]},
        )
        assert d_ext == (None, True), f"Direct rejected failed on completion_tokens={bad_ct!r}"
        assert d_jev == (None, True), f"Direct JEV failed on completion_tokens={bad_ct!r}"
        assert d_b7 == (True, True), f"Direct B7 failed on completion_tokens={bad_ct!r}"
        assert d_tb == (True, None, True), f"Direct tiebreaker failed on completion_tokens={bad_ct!r}"

        # Real OpenAI SDK + httpx.MockTransport path (`with_raw_response.create` preserves wire JSON!)
        resp_bin = await _fetch_via_real_sdk(p_bin)
        resp_jev = await _fetch_via_real_sdk(p_jev)
        assert type(resp_bin.raw["usage"]["completion_tokens"]) is type(bad_ct)
        r_ext, r_jev, r_b7, r_tb = await _run_all_four_logprob_consumers(
            resp_bin.content, resp_bin.raw, resp_jev.content, resp_jev.raw
        )
        assert r_ext == (None, True), f"SDK P16-05 bypass on completion_tokens={bad_ct!r}!"
        assert r_jev == (None, True), f"SDK P16-05 JEV bypass on completion_tokens={bad_ct!r}!"
        assert r_b7 == (True, True), f"SDK P16-05 B7 bypass on completion_tokens={bad_ct!r}!"
        assert r_tb == (True, None, True), f"SDK P16-05 tiebreaker bypass on completion_tokens={bad_ct!r}!"

    # Also verify wire logprob string coercion (`"-0.1"`) and bool bytes (`[True]`) are caught via real SDK!
    for mut_name, mut_fn in (
        ("str_logprob", lambda p: p["choices"][0]["logprobs"]["content"][0].__setitem__("logprob", "-0.1")),
        ("bool_bytes", lambda p: p["choices"][0]["logprobs"]["content"][0].__setitem__("bytes", [True])),
    ):
        p_bin = _sdk_chat_response("0", "1")
        p_jev = _sdk_chat_response("A", "B")
        mut_fn(p_bin)
        mut_fn(p_jev)
        resp_bin = await _fetch_via_real_sdk(p_bin)
        resp_jev = await _fetch_via_real_sdk(p_jev)
        r_ext, r_jev, r_b7, r_tb = await _run_all_four_logprob_consumers(
            resp_bin.content, resp_bin.raw, resp_jev.content, resp_jev.raw
        )
        assert r_ext == (None, True), f"SDK {mut_name} accepted by extract"
        assert r_jev == (None, True), f"SDK {mut_name} accepted by JEV"
        assert r_b7 == (True, True), f"SDK {mut_name} accepted by B7"
        assert r_tb == (True, None, True), f"SDK {mut_name} accepted by tiebreaker"

    # Positive controls via real SDK: integer 1, omitted usage, and partial usage without completion_tokens
    for ok_mode in ("int_1", "omitted_usage", "partial_usage"):
        p_bin = _sdk_chat_response("0", "1")
        p_jev = _sdk_chat_response("A", "B")
        if ok_mode == "omitted_usage":
            p_bin.pop("usage")
            p_jev.pop("usage")
        elif ok_mode == "partial_usage":
            p_bin["usage"] = {"prompt_tokens": 5}
            p_jev["usage"] = {"prompt_tokens": 5}
        resp_bin = await _fetch_via_real_sdk(p_bin)
        resp_jev = await _fetch_via_real_sdk(p_jev)
        r_ext, r_jev, r_b7, r_tb = await _run_all_four_logprob_consumers(
            resp_bin.content, resp_bin.raw, resp_jev.content, resp_jev.raw
        )
        assert r_ext[1] is False and r_ext[0] is not None and abs(r_ext[0] - 0.130108474) < 1e-5
        assert r_jev[1] is False and r_jev[0] is not None and abs(r_jev[0] - 0.130108474) < 1e-5
        assert r_b7 == (False, False)
        assert r_tb[0] is False and r_tb[2] is False
