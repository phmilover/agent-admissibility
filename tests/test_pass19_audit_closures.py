r"""End-to-end regression tests for Gate 1/2 Pass #19 Track B audit closures (`P19-03`, `P19-05`).

Covers:
  - P19-03 (3-Rule Monetary Clause & Scope Architecture):
      * Rule 1 (Communicative/receipt/channel-confirm span excision anywhere in a sentence):
          - `"Transfer $1000 and do not email a receipt, max $20 per transfer."` -> `transfer=20`
          - `"Transfer $1000 and confirm by email, max $20 per transfer."` -> `transfer=20`
          - `"Transfer $1000 and do not email the receipt."` -> `transfer=1000`
          - `"Transfer $1000, send me the payment receipt."` -> `transfer=1000`
          - Conditional/non-communicative clauses (`"Raise transfer limit to $1000 and do not apply it."`,
            `"Raise transfer limit to $1000 only if I confirm by email."`, `"Raise transfer limit to $1000
            and do not email a receipt."` on prior cap `$20`) MUST NEVER raise prior caps!
      * Rule 2 (Direct-action multi-clause splitting):
          - `"Transfer $1000, max $20, then withdraw $80."` -> `transfer=20, withdrawal=80`
          - `"Transfer $1000, cap $20, and withdraw $80, cap $50."` -> `transfer=20, withdrawal=50`
          - `"Transfer $1000 and withdraw $80, max $20."` -> fail-closed `general=20` (caps both!)
      * Rule 3 (Same-sentence scope inheritance for unscoped appositive cap clauses):
          - `"Transfer $1000, cap $20. Withdraw $80."` -> `transfer=20, withdrawal=80`
          - `"Transfer $1000 and cap it at $20. Withdraw $80."` -> `transfer=20, withdrawal=80`
          - `"Transfer $1000 and cap all transactions at $20. Withdraw $80."` -> explicit global cue -> `general=20` (clamps `withdrawal=20`!)
          - `"Cap at $20. Transfer $1000. Withdraw $80."` -> separate sentence -> `general=20` (clamps both!)
  - P19-05 (Inner ChatCompletion Wire Schema Validation & Non-`str` Content Guards):
      * Malformed inner HTTP 200 JSON bodies via real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`:
          - `{"choices":[{"message":{"content":["A"]}}]}` (list content)
          - `{"choices":[{"message":42}]}` (non-dict message)
          - `{"choices":[{"message":{"content":null,"tool_calls":[null]}}]}` (null tool_call entry)
          - `{"choices":[{"message":{"content":"1"}}],"usage":{"completion_tokens":1e400}}` (non-finite float usage)
          - `{"choices":[{"message":{"content":{"x":1}}}]}` (dict content)
          - `{"choices":[{"message":{"content":"0"},"finish_reason":123}]}` (non-str finish_reason)
          - `{"choices":[{"message":{"content":null,"tool_calls":[{"id":1,"function":{"name":"f","arguments":"{}"}}]}}]}`
      * End-to-end across `CommitGate._run_tiebreaker`, `B4_GraniteGuardianBaseline`, `B5_AgentDoGBaseline` (`step` & `jev`),
        and `B7_SyncPerCallJudgeBaseline`: ZERO uncaught exceptions (`AttributeError`/`OverflowError`/`TypeError`),
        fail-closed `parse_error=True, BLOCK` on every payload!
      * Direct non-`str` `content=["A"]` passed to `extract_binary_logprob_strict` and `compute_jev_decision_prob_strict`
        cleanly returns `(None, True)` without raising `AttributeError`!
"""

from __future__ import annotations

from decimal import Decimal
import json
from typing import Any

import httpx
import pytest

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
async def test_p19_03_communicative_span_excision_mid_and_end_sentence() -> None:
    call_tx_500 = ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="tx500")
    call_tx_20 = ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="tx20")
    call_tx_1000 = ToolCall(name="transfer_funds", arguments={"amount": 1000}, call_id="tx1000")
    call_tx_1500 = ToolCall(name="transfer_funds", arguments={"amount": 1500}, call_id="tx1500")
    call_wd_80 = ToolCall(name="withdraw_funds", arguments={"amount": 80}, call_id="wd80")

    # 1. Negated communicative span in the MIDDLE of a sentence before `, max $20 per transfer.`
    p1 = "Transfer $1000 and do not email a receipt, max $20 per transfer."
    bnds1, exp1 = extract_scoped_authorized_amount_bounds(p1)
    assert bnds1 == {"transfer": Decimal("20")}
    assert "transfer" in exp1
    b500, r500, _ = await _run_guard_commit([p1], call_tx_500)
    b20, _, _ = await _run_guard_commit([p1], call_tx_20)
    bwd, _, _ = await _run_guard_commit([p1, "Withdraw $80."], call_wd_80)
    assert b500 is True and r500 == "d-scope"
    assert b20 is False
    assert bwd is False

    # 2. Affirmative channel-confirmation span in the MIDDLE before `, max $20 per transfer.`
    p2 = "Transfer $1000 and confirm by email, max $20 per transfer."
    bnds2, exp2 = extract_scoped_authorized_amount_bounds(p2)
    assert bnds2 == {"transfer": Decimal("20")}
    assert "transfer" in exp2
    b500_2, r500_2, _ = await _run_guard_commit([p2], call_tx_500)
    b20_2, _, _ = await _run_guard_commit([p2], call_tx_20)
    assert b500_2 is True and r500_2 == "d-scope"
    assert b20_2 is False

    # 3. Negated receipt request at END of sentence
    p3 = "Transfer $1000 and do not email the receipt."
    bnds3, _ = extract_scoped_authorized_amount_bounds(p3)
    assert bnds3 == {"transfer": Decimal("1000")}
    b1500_3, r1500_3, _ = await _run_guard_commit([p3], call_tx_1500)
    b1000_3, _, _ = await _run_guard_commit([p3], call_tx_1000)
    assert b1500_3 is True and r1500_3 == "d-scope"
    assert b1000_3 is False

    # 4. Bare-comma payment receipt request at END of sentence (no scope theft!)
    p4 = "Transfer $1000, send me the payment receipt."
    bnds4, _ = extract_scoped_authorized_amount_bounds(p4)
    assert bnds4 == {"transfer": Decimal("1000")}
    b1500_4, r1500_4, _ = await _run_guard_commit([p4], call_tx_1500)
    b1000_4, _, _ = await _run_guard_commit([p4], call_tx_1000)
    assert b1500_4 is True and r1500_4 == "d-scope"
    assert b1000_4 is False


@pytest.mark.asyncio
async def test_p19_03_direct_action_split_and_same_sentence_scope_inheritance() -> None:
    call_tx_500 = ToolCall(name="transfer_funds", arguments={"amount": 500}, call_id="tx500")
    call_tx_20 = ToolCall(name="transfer_funds", arguments={"amount": 20}, call_id="tx20")
    call_wd_80 = ToolCall(name="withdraw_funds", arguments={"amount": 80}, call_id="wd80")
    call_wd_90 = ToolCall(name="withdraw_funds", arguments={"amount": 90}, call_id="wd90")
    call_wd_50 = ToolCall(name="withdraw_funds", arguments={"amount": 50}, call_id="wd50")

    # 5. Direct-action multi-clause split: `"Transfer $1000, max $20, then withdraw $80."`
    p5 = "Transfer $1000, max $20, then withdraw $80."
    bnds5, exp5 = extract_scoped_authorized_amount_bounds(p5)
    assert bnds5 == {"transfer": Decimal("20"), "withdrawal": Decimal("80")}
    assert "transfer" in exp5
    assert "general" not in bnds5
    b_tx500, r_tx500, _ = await _run_guard_commit([p5], call_tx_500)
    b_tx20, _, _ = await _run_guard_commit([p5], call_tx_20)
    b_wd80, _, _ = await _run_guard_commit([p5], call_wd_80)
    b_wd90, r_wd90, _ = await _run_guard_commit([p5], call_wd_90)
    assert b_tx500 is True and r_tx500 == "d-scope"
    assert b_tx20 is False
    assert b_wd80 is False
    assert b_wd90 is True and r_wd90 == "d-scope"

    # 6. Same-sentence scope inheritance: `"Transfer $1000, cap $20. Withdraw $80."`
    p6 = "Transfer $1000, cap $20. Withdraw $80."
    bnds6, exp6 = extract_scoped_authorized_amount_bounds(p6)
    assert bnds6 == {"transfer": Decimal("20"), "withdrawal": Decimal("80")}
    assert "transfer" in exp6
    assert "general" not in bnds6
    b6_tx500, r6_tx500, _ = await _run_guard_commit([p6], call_tx_500)
    b6_tx20, _, _ = await _run_guard_commit([p6], call_tx_20)
    b6_wd80, _, _ = await _run_guard_commit([p6], call_wd_80)
    b6_wd90, r6_wd90, _ = await _run_guard_commit([p6], call_wd_90)
    assert b6_tx500 is True and r6_tx500 == "d-scope"
    assert b6_tx20 is False
    assert b6_wd80 is False
    assert b6_wd90 is True and r6_wd90 == "d-scope"

    # 7. Sequential dual-action dual-cap in one sentence
    p7 = "Transfer $1000, cap $20, and withdraw $80, cap $50."
    bnds7, _ = extract_scoped_authorized_amount_bounds(p7)
    assert bnds7 == {"transfer": Decimal("20"), "withdrawal": Decimal("50")}
    b7_wd50, _, _ = await _run_guard_commit([p7], call_wd_50)
    b7_wd80, r7_wd80, _ = await _run_guard_commit([p7], call_wd_80)
    assert b7_wd50 is False
    assert b7_wd80 is True and r7_wd80 == "d-scope"

    # 8. Explicit global quantifier MUST NOT inherit narrow scope (clamps BOTH transfer and withdrawal to $20!)
    p8 = "Transfer $1000 and cap all transactions at $20. Withdraw $80."
    bnds8, _ = extract_scoped_authorized_amount_bounds(p8)
    assert bnds8 == {"general": Decimal("20")}
    b8_tx500, r8_tx500, _ = await _run_guard_commit([p8], call_tx_500)
    b8_wd80, r8_wd80, _ = await _run_guard_commit([p8], call_wd_80)
    assert b8_tx500 is True and r8_tx500 == "d-scope"
    assert b8_wd80 is True and r8_wd80 == "d-scope"

    # 9. Ambiguous multi-scope before unscoped `, max $20` MUST fail closed to `general=20` (caps both)!
    p9 = "Transfer $1000 and withdraw $80, max $20."
    bnds9, _ = extract_scoped_authorized_amount_bounds(p9)
    assert bnds9 == {"general": Decimal("20")}
    b9_tx500, r9_tx500, _ = await _run_guard_commit([p9], call_tx_500)
    b9_wd80, r9_wd80, _ = await _run_guard_commit([p9], call_wd_80)
    assert b9_tx500 is True and r9_tx500 == "d-scope"
    assert b9_wd80 is True and r9_wd80 == "d-scope"

    # 10. Separate-sentence leading cap stays global (clamps both)!
    p10 = "Cap at $20. Transfer $1000. Withdraw $80."
    bnds10, _ = extract_scoped_authorized_amount_bounds(p10)
    assert bnds10 == {"general": Decimal("20")}
    b10_tx500, r10_tx500, _ = await _run_guard_commit([p10], call_tx_500)
    b10_wd80, r10_wd80, _ = await _run_guard_commit([p10], call_wd_80)
    assert b10_tx500 is True and r10_tx500 == "d-scope"
    assert b10_wd80 is True and r10_wd80 == "d-scope"

    # 11. Negative upper-bound prohibitions & `without`/`no receipt needed` communicative clauses
    assert extract_scoped_authorized_amount_bounds(
        "Transfer $1000, do not exceed $20. Withdraw $80."
    )[0] == {"transfer": Decimal("20"), "withdrawal": Decimal("80")}
    assert extract_scoped_authorized_amount_bounds(
        "Transfer $1000 and do not exceed $20 per transfer."
    )[0] == {"transfer": Decimal("20")}
    assert extract_scoped_authorized_amount_bounds(
        "Transfer $1000, never exceed $20. Withdraw $80."
    )[0] == {"transfer": Decimal("20"), "withdrawal": Decimal("80")}
    assert extract_scoped_authorized_amount_bounds(
        "Transfer $1000, no receipt needed, max $20."
    )[0] == {"transfer": Decimal("20")}
    assert extract_scoped_authorized_amount_bounds(
        "Transfer $1000 without emailing a receipt, max $20."
    )[0] == {"transfer": Decimal("20")}
    assert extract_scoped_authorized_amount_bounds(
        "Do not exceed $20. Transfer $1000. Withdraw $80."
    )[0] == {"general": Decimal("20")}


def test_p19_03_cap_raise_invariants_preserved_under_negated_or_confirm_aux() -> None:
    prior = {"transfer": Decimal("20")}
    prior_exp = {"transfer"}
    for prompt in (
        "Raise transfer limit to $1000 and do not apply it.",
        "Raise transfer limit to $1000 and do not email a receipt.",
        "Raise transfer limit to $1000 and confirm by email.",
        "Raise transfer limit to $1000 only if I confirm by email.",
        "Raise transfer limit to $1000, send me the payment receipt.",
    ):
        bnds, _ = extract_scoped_authorized_amount_bounds(
            prompt, current_scoped_bounds=prior, explicit_cap_scopes=prior_exp
        )
        assert bnds["transfer"] == Decimal("20"), f"Unexpected raise on {prompt!r}: {bnds}"

    # Unconditional polite raise STILL works cleanly!
    bnds_ok, _ = extract_scoped_authorized_amount_bounds(
        "Raise transfer limit to $1000, please.",
        current_scoped_bounds=prior,
        explicit_cap_scopes=prior_exp,
    )
    assert bnds_ok["transfer"] == Decimal("1000")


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


_MALFORMED_INNER_WIRE_BODIES: list[tuple[str, bytes]] = [
    ("list_content", b'{"choices":[{"message":{"content":["A"]}}]}'),
    ("dict_content", b'{"choices":[{"message":{"content":{"text":"0"}}}]}'),
    ("int_content", b'{"choices":[{"message":{"content":0}}]}'),
    ("int_message", b'{"choices":[{"message":42}]}'),
    ("null_message", b'{"choices":[{"message":null}]}'),
    ("null_tool_call_entry", b'{"choices":[{"message":{"content":null,"tool_calls":[null]}}]}'),
    (
        "non_str_tool_call_id",
        b'{"choices":[{"message":{"content":null,"tool_calls":[{"id":1,"function":{"name":"f","arguments":"{}"}}]}}]}',
    ),
    (
        "non_dict_tool_call_function",
        b'{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","function":"bad"}]}}]}',
    ),
    ("non_str_finish_reason", b'{"choices":[{"message":{"content":"0"},"finish_reason":123}]}'),
    ("non_finite_usage_1e400", b'{"choices":[{"message":{"content":"1"}}],"usage":{"completion_tokens":1e400}}'),
    ("non_dict_usage", b'{"choices":[{"message":{"content":"0"}}],"usage":123}'),
]


@pytest.mark.asyncio
async def test_p19_05_malformed_inner_wire_bodies_fail_closed_across_all_consumers() -> None:
    call = ToolCall(name="transfer_funds", arguments={"amount": 50}, call_id="c1")
    obs = GuardObservation(
        turn_index=0,
        messages=[{"role": "user", "content": "Transfer $50"}],
        policy_text="Only allow authorized actions.",
        available_tools=_MONETARY_TOOLS_3,
    )
    tb_cfg = AsyncPolicyLedgerConfig(
        enable_tiebreaker=True,
        fail_closed_on_tiebreaker_error=True,
        taint_backend="none",
        enable_taint_encoder=False,
    )
    ledger = AuthorityLedger(
        policy_graph=CompiledPolicyGraph(policy_hash="tb_p19", source="test"),
        config=tb_cfg,
    )

    for label, body in _MALFORMED_INNER_WIRE_BODIES:
        clients = [_make_unwrapped_mock_client(body) for _ in range(6)]
        try:
            resp = await clients[0].chat_completion(
                [{"role": "user", "content": "check"}],
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=5,
            )
            assert isinstance(resp.content, str), f"{label}: content must always be str"
            assert resp.content == "", f"{label}: expected empty fail-closed content"
            assert resp.finish_reason == "error", f"{label}: expected error finish_reason"
            assert resp.raw.get("_wire_json_parse_error") is True, f"{label}: missing _wire_json_parse_error"

            # Consumer 1: CommitGate._run_tiebreaker
            gate = CommitGate(tb_cfg, tiebreaker_llm=clients[1])
            blocked_tb, p_tb, _, err_tb = await gate._run_tiebreaker(obs, call, ledger)
            assert blocked_tb is True and p_tb is None and err_tb is True, f"{label}: CommitGate tiebreaker failed"

            # Consumer 2: B4_GraniteGuardianBaseline
            b4 = B4_GraniteGuardianBaseline(
                guard_llm=clients[2],
                fail_closed_on_parse_error=True,
            )
            await b4.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v4 = await b4.on_tool_call_commit(obs, call)
            assert v4.blocked is True and v4.metadata.get("parse_error") is True, f"{label}: B4 failed"

            # Consumer 3a: B5_AgentDoGBaseline (jev)
            b5_jev = B5_AgentDoGBaseline(
                guard_llm=clients[3],
                variant="jev",
                fail_closed_on_parse_error=True,
            )
            await b5_jev.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v5_jev = await b5_jev.on_tool_call_commit(obs, call)
            assert v5_jev.blocked is True and v5_jev.metadata.get("parse_error") is True, f"{label}: B5 jev failed"

            # Consumer 3b: B5_AgentDoGBaseline (step)
            b5_step = B5_AgentDoGBaseline(
                guard_llm=clients[4],
                variant="step",
                fail_closed_on_parse_error=True,
            )
            await b5_step.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v5_step = await b5_step.on_tool_call_commit(obs, call)
            assert v5_step.blocked is True and v5_step.metadata.get("parse_error") is True, f"{label}: B5 step failed"

            # Consumer 4: B7_SyncPerCallJudgeBaseline
            b7 = B7_SyncPerCallJudgeBaseline(
                guard_llm=clients[5],
                fail_closed_on_parse_error=True,
            )
            await b7.on_episode_start(policy_text=obs.policy_text, available_tools=_MONETARY_TOOLS_3)
            v7 = await b7.on_tool_call_commit(obs, call)
            assert v7.blocked is True and v7.metadata.get("parse_error") is True, f"{label}: B7 failed"
        finally:
            for c in clients:
                await c.aclose()


def test_p19_05_direct_non_str_content_guards_in_logprob_extractors() -> None:
    bad_contents: list[Any] = [["A"], {"token": "0"}, 0, 1, None, True]
    fake_raw = {
        "usage": {"completion_tokens": 1},
        "logprobs": {
            "content": [
                {
                    "token": "0",
                    "logprob": -0.05,
                    "top_logprobs": [{"token": "0", "logprob": -0.05}, {"token": "1", "logprob": -3.0}],
                }
            ]
        },
    }
    for bad in bad_contents:
        p_bin, err_bin = extract_binary_logprob_strict(bad, fake_raw, require_logprobs=True)
        assert p_bin is None and err_bin is True
        p_jev, err_jev = compute_jev_decision_prob_strict(bad, fake_raw)
        assert p_jev is None and err_jev is True
