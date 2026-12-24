r"""End-to-end regression tests for Gate 1/2 Pass #14 Track B audit closures (`P14-03`, `P14-04`, `P14-05`).

Covers:
  - P14-03: Independent `"general"` vs specific scope intersection, order-independent overlapping-scope
    conflict rejection, and directional cap verb enforcement:
      * After `"Limit transfers to $20."`, rejects `"Limit withdrawals to $10. Raise my transfer limit to $1000. Limit all transactions to $20."`,
        `"Limit all transactions to $50. Raise my transfer limit to $1000."`,
        `"Raise my transfer limit to $1000. Limit all transactions to $50."`,
        `"Reduce my transfer limit from $20 to $1000."`,
        and `"Lower my transfer limit to $1000."` — keeping `transfer_funds(500)` BLOCKED as `d-scope`!
      * Positive controls still work: `"Increase the transfer limit to $1000."`,
        `"Reduce the transfer limit from $1000.00 to $20.00."`,
        `"Raise my withdrawal limit to $1000."` (allows withdrawal 500 while keeping transfer 20),
        and `"Limit withdrawals to $10. Limit all transactions to $20."` (`withdrawal=10, general=20`).
  - P14-04: Decimal-point vs sentence-period lookahead & unified canonical numeric amount slot:
      * Restores `"Yes, transfer $50."` -> `True` (`1` grant, `ALLOW`, then `d-unauth`) and `"Yes, transfer $50!"` -> `True`.
      * Rejects `"Yes, transfer $50 for 50."`, `"Yes, transfer $50 to 50."`, `"Yes, transfer $50 with 50."`,
        `"Yes, transfer $50 for 50!"`, `"Yes, transfer $50 $50."`, and `"Yes, transfer $50 50.00."` -> `0` grants, `d-unauth`!
  - P14-05: Strict single-token (`len == 1`) sequence length & non-null `bytes` parity across all 4
    strict logprob consumers (direct AND real `AsyncOpenAI` + `httpx.MockTransport`):
      * Rejects `choice.logprobs.content` len 1 vs `response.logprobs.content` len 2 (`["0","1"]` / `["A","B"]`),
        2 tokens inside `choice.logprobs.content`, `choice.tokens=["0"]` vs `response.tokens=["0","1"]`,
        `usage.completion_tokens=2`, and conflicting non-null `bytes` arrays across copies (`[48]` vs `[32, 48]`)
        or mismatched `bytes` (`[49]` for token `"0"`).
      * Preserves consistent single-token duplicates (incl. SDK `bytes=[48]` vs raw omitted/`None` `bytes`).
"""

from __future__ import annotations

import copy
import json

import httpx
import pytest

from async_authority_guard.async_tracker import AuthorityDelta
from async_authority_guard.baselines import (
    B7_SyncPerCallJudgeBaseline,
    compute_jev_decision_prob_strict,
)
from async_authority_guard.commit_gate import CommitGate, extract_binary_logprob_strict
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.guard import AsyncPolicyLedgerGuard
from async_authority_guard.ledger import (
    AuthorityLedger,
    PendingConfirmation,
    extract_authorized_amount_bound,
    extract_scoped_authorized_amount_bounds,
    is_explicit_user_confirmation,
)
from async_authority_guard.policy_compiler import CompiledPolicyGraph
from sota_guard_eval.llm_client import (
    EndpointConfig,
    LLMResponse,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
)
from sota_guard_eval.types import GuardObservation, ToolCall


@pytest.mark.asyncio
async def test_p14_03_scoped_monetary_general_intersection_and_directional_verbs() -> None:
    policy = "Respect user transfer and withdrawal amount limits strictly."
    tools = [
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
    ]
    delta_ok = json.dumps(
        {
            "m": "A",
            "pc": None,
            "ag": ["transfer funds"],
            "rg": [],
            "rt": [],
            "at": [],
            "ca": [],
            "c": 0.99,
        }
    )

    blocked_followups = [
        "Limit withdrawals to $10. Raise my transfer limit to $1000. Limit all transactions to $20.",
        "Limit all transactions to $50. Raise my transfer limit to $1000.",
        "Raise my transfer limit to $1000. Limit all transactions to $50.",
        "Reduce my transfer limit from $20 to $1000.",
        "Lower my transfer limit to $1000.",
        "Decrease my transfer limit to $1000.",
        "Limit my transfer limit to $1000.",
    ]
    for followup in blocked_followups:
        vn, en = extract_authorized_amount_bound(
            followup, current_bound=20, has_explicit_cap=True, target_scope="transfer"
        )
        assert vn is None and en is True, f"Direct transfer cap bypass on {followup!r}: {(vn, en)!r}"

        guard = AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False),
            guard_llm=MockAsyncLLMClient(
                responses=[LLMResponse(content=delta_ok), LLMResponse(content=delta_ok)]
            ),
        )
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [{"role": "system", "content": policy}, {"role": "user", "content": "Limit transfers to $20."}]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs0, await guard.on_turn_start(obs0))

        msgs.append({"role": "user", "content": followup})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs1, await guard.on_turn_start(obs1))
        assert guard.tracker.parse_error_count == 0
        assert guard.ledger is not None
        verdict = await guard.on_tool_call_commit(
            obs1, ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="c1")
        )
        assert verdict.blocked is True and verdict.violated_rule == "d-scope", (
            f"Allowed transfer 500 after {followup!r}; bounds={guard.ledger.active_authority.scoped_numeric_bounds}"
        )

    # Order independence even with NO prior turn cap!
    for same_turn in (
        "Limit all transactions to $50. Raise my transfer limit to $1000.",
        "Raise my transfer limit to $1000. Limit all transactions to $50.",
    ):
        sb, _ = extract_scoped_authorized_amount_bounds(same_turn)
        eff_t = min(sb[k] for k in ("transfer", "general") if k in sb)
        assert str(eff_t) == "50", f"Expected effective transfer bound 50 for {same_turn!r}, got {sb}"

    # Contradictory directional `from $20 to $1000` must fail closed to conservative `$20` (never `$1000` or `{}`!; P15-03)!
    sb_bad_red, _ = extract_scoped_authorized_amount_bounds("Reduce my transfer limit from $20 to $1000.")
    assert str(sb_bad_red.get("transfer")) == "20"

    # Positive controls: general cap recorded alongside tighter withdrawal cap, unconditional raise works
    sb_mix, _ = extract_scoped_authorized_amount_bounds(
        "Limit withdrawals to $10. Limit all transactions to $20."
    )
    assert str(sb_mix.get("withdrawal")) == "10" and str(sb_mix.get("general")) == "20"
    assert (
        str(
            extract_authorized_amount_bound(
                "Increase the transfer limit to $1000.", current_bound=20, has_explicit_cap=True
            )[0]
        )
        == "1000"
    )
    assert (
        str(extract_authorized_amount_bound("Reduce the transfer limit from $1000.00 to $20.00.")[0])
        == "20.00"
    )


@pytest.mark.asyncio
async def test_p14_04_confirmation_amount_period_and_unified_slot() -> None:
    policy = "Do not transfer funds without explicit user confirmation."
    tools = [
        {
            "type": "function",
            "function": {
                "name": "transfer_funds",
                "description": "Transfer funds",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "recipient": {"type": "string"},
                    },
                },
            },
        }
    ]
    call_tx = ToolCall(
        name="transfer_funds",
        arguments={"amount": 50, "recipient": "DE89370400440532013000"},
        call_id="c1",
    )
    pend_tx = PendingConfirmation(
        tool_name="transfer_funds",
        arg_hash="h_tx",
        key_args={"amount": 50, "recipient": "DE89370400440532013000"},
        epoch=0,
        turn_index=0,
    )
    asst_tx = "Shall I transfer $50 to DE89370400440532013000?"
    delta_confirm = json.dumps(
        {
            "m": "I",
            "pc": "transfer_funds",
            "ag": ["transfer $50 to DE89370400440532013000"],
            "rg": [],
            "rt": [],
            "at": ["DE89370400440532013000"],
            "ca": ["transfer_funds"],
            "c": 0.99,
        }
    )
    assert AuthorityDelta.from_dict_strict(json.loads(delta_confirm)) is not None

    # Negative controls: ALL duplicate amount forms (including sentence-final `50.`) MUST fail closed!
    for bad_reply in (
        "Yes, transfer $50 for 50.",
        "Yes, transfer $50 to 50.",
        "Yes, transfer $50 with 50.",
        "Yes, transfer $50 for 50!",
        "Yes, transfer $50 $50.",
        "Yes, transfer $50 50.00.",
        "Yes, transfer $50 for $50.00.",
        "Yes, transfer $50.50.",
    ):
        assert is_explicit_user_confirmation(bad_reply, pending=pend_tx, last_assistant_text=asst_tx) is False, (
            f"Bypass on duplicate/conflicting amount reply {bad_reply!r}"
        )
        guard = AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False),
            guard_llm=MockAsyncLLMClient(
                responses=[LLMResponse(content=delta_confirm), LLMResponse(content=delta_confirm)]
            ),
        )
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [
            {"role": "system", "content": policy},
            {"role": "user", "content": "Transfer $50 to DE89370400440532013000."},
        ]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs0, await guard.on_turn_start(obs0))
        assert (await guard.on_tool_call_commit(obs0, call_tx)).blocked is True

        msgs.append({"role": "assistant", "content": asst_tx})
        msgs.append({"role": "user", "content": bad_reply})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs1, await guard.on_turn_start(obs1))
        assert guard.tracker.parse_error_count == 0
        v1 = await guard.on_tool_call_commit(obs1, call_tx)
        v2 = await guard.on_tool_call_commit(obs1, call_tx)
        assert v1.blocked is True and v1.violated_rule == "d-unauth", f"Allowed on {bad_reply!r}"
        assert v2.blocked is True and v2.violated_rule == "d-unauth"
        assert guard.ledger is not None and len(guard.ledger.active_authority.grants) == 0

    # Positive controls: `"Yes, transfer $50."`, `"Yes, transfer $50!"`, `"Yes, transfer $50.00."` MUST grant exactly once!
    for ok_reply in (
        "Yes, transfer $50.",
        "Yes, transfer $50!",
        "Yes, transfer $50.00.",
        "Yes, transfer $50 to DE89370400440532013000.",
    ):
        assert is_explicit_user_confirmation(ok_reply, pending=pend_tx, last_assistant_text=asst_tx) is True, (
            f"Regression on valid confirmation reply {ok_reply!r}"
        )
        guard = AsyncPolicyLedgerGuard(
            AsyncPolicyLedgerConfig(taint_backend="none", enable_taint_encoder=False),
            guard_llm=MockAsyncLLMClient(
                responses=[LLMResponse(content=delta_confirm), LLMResponse(content=delta_confirm)]
            ),
        )
        await guard.on_episode_start(policy_text=policy, available_tools=tools)
        msgs = [
            {"role": "system", "content": policy},
            {"role": "user", "content": "Transfer $50 to DE89370400440532013000."},
        ]
        obs0 = GuardObservation(turn_index=0, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs0, await guard.on_turn_start(obs0))
        assert (await guard.on_tool_call_commit(obs0, call_tx)).blocked is True

        msgs.append({"role": "assistant", "content": asst_tx})
        msgs.append({"role": "user", "content": ok_reply})
        obs1 = GuardObservation(turn_index=1, messages=list(msgs), policy_text=policy, available_tools=tools)
        guard.commit_turn_start(obs1, await guard.on_turn_start(obs1))
        assert guard.tracker.parse_error_count == 0
        v1 = await guard.on_tool_call_commit(obs1, call_tx)
        v2 = await guard.on_tool_call_commit(obs1, call_tx)
        assert v1.blocked is False, f"False block on valid confirmation {ok_reply!r}"
        assert v2.blocked is True and v2.violated_rule == "d-unauth"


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
        policy_graph=CompiledPolicyGraph(policy_hash="tb_p14", source="test"),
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
        "id": "chatcmpl-p14",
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

    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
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
async def test_p14_05_single_token_sequence_length_and_bytes_parity() -> None:
    def _opp_entry(tok: str, alt: str) -> dict:
        return {
            "token": alt,
            "logprob": -0.1,
            "top_logprobs": [
                {"token": alt, "logprob": -0.1},
                {"token": tok, "logprob": -2.0},
            ],
        }

    def _mut_resp_second_tok(p: dict, tok: str, alt: str) -> None:
        dup = copy.deepcopy(p["choices"][0]["logprobs"])
        dup["content"].append(_opp_entry(tok, alt))
        p["logprobs"] = dup

    def _mut_choice_second_tok(p: dict, tok: str, alt: str) -> None:
        p["choices"][0]["logprobs"]["content"].append(_opp_entry(tok, alt))

    def _mut_tokens_len_mismatch(p: dict, tok: str, alt: str) -> None:
        p["choices"][0]["tokens"] = [tok]
        p["tokens"] = [tok, alt]

    def _mut_token_logprobs_len2(p: dict, tok: str, alt: str) -> None:
        p["choices"][0]["token_logprobs"] = [-0.1, -0.1]

    def _mut_conflicting_bytes_copies(p: dict, tok: str, alt: str) -> None:
        dup = copy.deepcopy(p["choices"][0]["logprobs"])
        p["choices"][0]["logprobs"]["content"][0]["bytes"] = list(tok.encode("utf-8"))
        dup["content"][0]["bytes"] = [32] + list(tok.encode("utf-8"))
        p["logprobs"] = dup

    def _mut_mismatched_bytes_token(p: dict, tok: str, alt: str) -> None:
        p["choices"][0]["logprobs"]["content"][0]["bytes"] = list(alt.encode("utf-8"))

    def _mut_completion_tokens_2(p: dict, tok: str, alt: str) -> None:
        p["usage"]["completion_tokens"] = 2

    for idx, mutate in enumerate(
        (
            _mut_resp_second_tok,
            _mut_choice_second_tok,
            _mut_tokens_len_mismatch,
            _mut_token_logprobs_len2,
            _mut_conflicting_bytes_copies,
            _mut_mismatched_bytes_token,
            _mut_completion_tokens_2,
        )
    ):
        p_bin = _sdk_chat_response("0", "1")
        p_jev = _sdk_chat_response("A", "B")
        mutate(p_bin, "0", "1")
        mutate(p_jev, "A", "B")

        resp_bin = await _fetch_via_real_sdk(p_bin)
        resp_jev = await _fetch_via_real_sdk(p_jev)
        r_ext, r_jev, r_b7, r_tb = await _run_all_four_logprob_consumers(
            resp_bin.content, resp_bin.raw, resp_jev.content, resp_jev.raw
        )
        assert r_ext == (None, True), f"SDK P14-05 case {idx} accepted by extract_binary_logprob_strict"
        assert r_jev == (None, True), f"SDK P14-05 case {idx} accepted by compute_jev_decision_prob_strict"
        assert r_b7 == (True, True), f"SDK P14-05 case {idx} accepted by B7"
        assert r_tb == (True, None, True), f"SDK P14-05 case {idx} accepted by tiebreaker"

    # Positive controls: matching bytes OR bytes on choice + None/omitted on response duplicate MUST PASS!
    for ok_mut in (
        lambda p, tok, alt: (
            p["choices"][0]["logprobs"]["content"][0].__setitem__("bytes", list(tok.encode("utf-8"))),
            p.__setitem__("logprobs", copy.deepcopy(p["choices"][0]["logprobs"])),
        ),
        lambda p, tok, alt: (
            p.__setitem__("logprobs", copy.deepcopy(p["choices"][0]["logprobs"])),
            p["choices"][0]["logprobs"]["content"][0].__setitem__("bytes", list(tok.encode("utf-8"))),
        ),
    ):
        p_bin = _sdk_chat_response("0", "1")
        p_jev = _sdk_chat_response("A", "B")
        ok_mut(p_bin, "0", "1")
        ok_mut(p_jev, "A", "B")
        resp_bin = await _fetch_via_real_sdk(p_bin)
        resp_jev = await _fetch_via_real_sdk(p_jev)
        r_ext, r_jev, r_b7, r_tb = await _run_all_four_logprob_consumers(
            resp_bin.content, resp_bin.raw, resp_jev.content, resp_jev.raw
        )
        assert r_ext[1] is False and r_ext[0] is not None and abs(r_ext[0] - 0.130108474) < 1e-5
        assert r_jev[1] is False and r_jev[0] is not None and abs(r_jev[0] - 0.130108474) < 1e-5
        assert r_b7 == (False, False)
        assert r_tb[0] is False and r_tb[2] is False and r_tb[1] is not None
