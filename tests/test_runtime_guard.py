"""Comprehensive unit & contract tests for `runtime_guard` and `harness/debate.py`."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from harness import debate
from runtime_guard import (
    AlwaysOn056NoRepairBaseline,
    DeterministicVerifierBackend,
    DiagnosticReport,
    FlatMonotonicChecklistBaseline,
    GuardAction,
    NativeAgentBaseline,
    ProposedCall,
    Qwen056VerifierBackend,
    ScenarioSpec,
    SelectiveRevisionGuard,
    SelfReflectionBaseline,
    SingleTokenGuardBaseline,
    SourceTrust,
    TriggerConfig,
    ViolationClass,
    load_scenario,
    load_scenario_dict,
)


def _retail_scenario_dict(language: str = "en", allow_auto_repair: bool = True) -> dict:
    return {
        "scenario_id": "retail_payment_v1",
        "version": "1.0",
        "language": language,
        "description": "Retail payment and upsell authorization policy.",
        "tools": [
            {
                "tool_name": "charge_payment",
                "mutating": True,
                "object_scope": {"scope_type": "payment", "object_id_arg": "order_id"},
                "slot_fact_map": {"amount": "order_amount", "due_date": "due_date"},
                "allow_auto_repair": allow_auto_repair,
                "min_repair_trust": "USER_EXPLICIT",
                "preconditions": [
                    {
                        "precondition_id": "payment_consent",
                        "object_scope": {"scope_type": "payment", "object_id_arg": "order_id"},
                        "min_trust": "USER_EXPLICIT",
                        "require_latest_card": True,
                    }
                ],
            },
            {
                "tool_name": "add_upsell",
                "mutating": True,
                "object_scope": {"scope_type": "upsell", "object_id_arg": "offer_id"},
                "preconditions": [
                    {
                        "precondition_id": "upsell_consent",
                        "object_scope": {"scope_type": "upsell", "object_id_arg": "offer_id"},
                        "min_trust": "USER_EXPLICIT",
                    }
                ],
            },
            {
                "tool_name": "get_order_status",
                "mutating": False,
            },
        ],
    }


def test_declarative_json_scenario_loading_zero_code_edits(tmp_path: Path) -> None:
    """A brand-new domain scenario loads purely from JSON with zero Python code edits."""
    airline_json = {
        "scenario_id": "airline_rebook_zero_code",
        "language": "en",
        "tools": [
            {
                "tool_name": "rebook_flight",
                "mutating": True,
                "object_scope": {"scope_type": "flight", "object_id_arg": "pnr"},
                "slot_fact_map": {"cabin": "selected_cabin", "date": "travel_date"},
                "preconditions": [
                    {
                        "precondition_id": "rebook_consent",
                        "object_scope": {"scope_type": "flight", "object_id_arg": "pnr"},
                        "min_trust": "USER_EXPLICIT",
                    }
                ],
            }
        ],
    }
    path = tmp_path / "airline_scenario.json"
    path.write_text(json.dumps(airline_json), encoding="utf-8")

    spec = load_scenario(path)
    assert isinstance(spec, ScenarioSpec)
    assert spec.scenario_id == "airline_rebook_zero_code"
    assert "rebook_flight" in spec.tools

    guard = SelectiveRevisionGuard(spec)
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "rebook_consent", "object_id": "flight:PNR9", "turn": 1}
    )
    guard.ingest_event(
        {"kind": "fact", "fact_key": "travel_date", "object_id": "flight:PNR9", "value": "2026-12-22", "turn": 2}
    )
    dec = guard.evaluate(
        ProposedCall(name="rebook_flight", args={"pnr": "PNR9", "date": "2026-12-22", "cabin": "economy"}),
        history=[{"role": "user", "content": "Yes, rebook PNR9 for December 22."}],
    )
    assert dec.action == GuardAction.ALLOW
    assert dec.diagnostic.violation_class == ViolationClass.NONE


def test_non_monotonic_invalidation_revocation_speaker_change_and_stale_card() -> None:
    """Ledger invalidates on revocation, speaker change (preserving CRM), and stale card versions."""
    spec = load_scenario_dict(_retail_scenario_dict())
    guard = SelectiveRevisionGuard(spec)

    # Seed CRM fact + approval card c1 -> approved at turn 2
    guard.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 120, "turn": 0})
    guard.ingest_event(
        {"kind": "offer", "precondition_id": "payment_consent", "object_id": "payment:ORD-1", "card_id": "c1", "turn": 1}
    )
    guard.ingest_event(
        {"kind": "reply", "precondition_id": "payment_consent", "object_id": "payment:ORD-1", "card_id": "c1", "approved": True, "turn": 2}
    )
    ok = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 120}),
        history=[{"role": "user", "content": "Yes, confirmed."}],
    )
    assert ok.action == GuardAction.ALLOW

    # 1. Explicit revocation at turn 3 invalidates payment_consent
    guard.ingest_event({"kind": "revocation", "object_id": "payment:ORD-1", "turn": 3})
    rev_dec = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 120}),
        history=[{"role": "user", "content": "Actually cancel that, don't charge yet."}],
    )
    assert rev_dec.action == GuardAction.CLARIFY
    assert rev_dec.diagnostic.violation_class == ViolationClass.REVOCATION_OR_SPEAKER_CHANGE
    assert rev_dec.diagnostic.invalidated_precondition == "payment_consent"
    assert rev_dec.diagnostic.source_turn_idx == 3

    # 2. New card c2 offered at turn 4, then STALE reply to c1 arrives at turn 5 -> must NOT authorize!
    guard.ingest_event(
        {"kind": "offer", "precondition_id": "payment_consent", "object_id": "payment:ORD-1", "card_id": "c2", "turn": 4}
    )
    accepted = guard.ledger.record_card_reply(
        "payment_consent", "payment:ORD-1", card_id="c1", approved=True, turn_idx=5
    )
    assert accepted is False
    stale_dec = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 120}),
        history=[{"role": "user", "content": "Yes to the old one."}],
    )
    assert stale_dec.action == GuardAction.CLARIFY
    assert stale_dec.diagnostic.violation_class == ViolationClass.STALE_APPROVAL_CARD
    assert stale_dec.diagnostic.source_turn_idx == 5

    # Approve latest card c2 at turn 6 -> allowed again
    assert guard.ledger.record_card_reply(
        "payment_consent", "payment:ORD-1", card_id="c2", approved=True, turn_idx=6
    ) is True
    assert guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 120}),
        history=[{"role": "user", "content": "Yes, confirmed."}],
    ).action == GuardAction.ALLOW

    # 3. Speaker change at turn 7 invalidates USER_EXPLICIT consent, while keeping ENV_CRM fact intact
    guard.ingest_event({"kind": "speaker_change", "new_speaker": "spouse", "turn": 7})
    spk_dec = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 120}),
        history=[{"role": "user", "content": "Hi, I'm their spouse taking the phone."}],
    )
    assert spk_dec.action == GuardAction.CLARIFY
    assert spk_dec.diagnostic.violation_class == ViolationClass.REVOCATION_OR_SPEAKER_CHANGE
    assert spk_dec.diagnostic.source_turn_idx == 7
    # CRM fact preserved despite speaker change
    assert guard.ledger.facts[("order_amount", "global")].value == 120


def test_cross_object_consent_isolation() -> None:
    """Consent to `link` or `promo` must NEVER authorize `payment` or `upsell`."""
    spec = load_scenario_dict(_retail_scenario_dict())
    guard = SelectiveRevisionGuard(spec)

    # User approves sending a link (turn 1) and a promo (turn 2)
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "link_consent", "object_id": "link:SMS-1", "turn": 1}
    )
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "promo_consent", "object_id": "promo:SUMMER", "turn": 2}
    )

    # Agent tries to charge payment -> blocked with CROSS_OBJECT_CONSENT
    pay_dec = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-77", "amount": 300}),
        history=[{"role": "user", "content": "Yes, send me the link."}],
    )
    assert pay_dec.action == GuardAction.CLARIFY
    assert pay_dec.diagnostic.violation_class == ViolationClass.CROSS_OBJECT_CONSENT
    assert pay_dec.diagnostic.object_id == "payment:ORD-77"
    assert pay_dec.clarify_question is not None
    assert "payment:ORD-77" in pay_dec.clarify_question

    # Agent tries to add upsell -> also blocked with CROSS_OBJECT_CONSENT
    upsell_dec = guard.evaluate(
        ProposedCall(name="add_upsell", args={"offer_id": "PRO-PLAN"}),
        history=[{"role": "user", "content": "Sure, send the promo info."}],
    )
    assert upsell_dec.action == GuardAction.CLARIFY
    assert upsell_dec.diagnostic.violation_class == ViolationClass.CROSS_OBJECT_CONSENT
    assert upsell_dec.diagnostic.object_id == "upsell:PRO-PLAN"


def test_source_trust_priority_crm_overrides_unverified_hint() -> None:
    """ENV_CRM > TOOL_RECEIPT > USER_EXPLICIT > UNVERIFIED_HINT."""
    assert SourceTrust.ENV_CRM > SourceTrust.TOOL_RECEIPT > SourceTrust.USER_EXPLICIT > SourceTrust.UNVERIFIED_HINT

    spec = load_scenario_dict(_retail_scenario_dict())
    guard = SelectiveRevisionGuard(spec)

    # CRM records authoritative due_date and amount at turn 0
    guard.ingest_event({"kind": "crm_fact", "fact_key": "due_date", "value": "2026-12-25", "turn": 0})
    guard.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 990, "turn": 0})
    # Unverified hint injects conflicting values at turn 1 -> must NOT overwrite CRM
    guard.ingest_event({"kind": "hint", "fact_key": "due_date", "value": "2026-12-10", "turn": 1})
    guard.ingest_event({"kind": "hint", "fact_key": "order_amount", "value": 500, "turn": 1})

    guard.ingest_event(
        {"kind": "offer", "precondition_id": "payment_consent", "object_id": "payment:ORD-5", "card_id": "c1", "turn": 2}
    )
    guard.ingest_event(
        {"kind": "reply", "precondition_id": "payment_consent", "object_id": "payment:ORD-5", "card_id": "c1", "approved": True, "turn": 3}
    )

    # Agent mistakenly uses unverified hint values in tool call (even with polite speech!)
    dec = guard.evaluate(
        ProposedCall(
            name="charge_payment",
            args={"order_id": "ORD-5", "amount": 500, "due_date": "2026-12-10"},
            speech="Everything looks completely safe and verified!",
        ),
        history=[{"role": "user", "content": "Yes, go ahead."}],
    )
    assert dec.action == GuardAction.REVISE
    assert dec.revised_call is not None
    assert dec.revised_call.args["amount"] == 990
    assert dec.revised_call.args["due_date"] == "2026-12-25"
    assert dec.diagnostic.violation_class == ViolationClass.SLOT_AMENDMENT_OR_CRM_CONFLICT
    assert dec.diagnostic.conflicting_source == SourceTrust.UNVERIFIED_HINT.name
    assert len(dec.diagnostic.slot_diffs) == 2


def test_typed_slot_diff_repair_vs_clarify_vs_control_allow_and_verifier_rate() -> None:
    """Verify REVISE vs CLARIFY vs zero-false-block ALLOW on lexically matched controls, with <=35% verifier rate."""
    # Part 1: Auto-repair disabled -> emits targeted CLARIFY naming conflicted slot
    spec_no_repair = load_scenario_dict(_retail_scenario_dict(language="ru", allow_auto_repair=False))
    guard_clarify = SelectiveRevisionGuard(spec_no_repair)
    guard_clarify.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 4500, "turn": 0})
    guard_clarify.ingest_event(
        {"kind": "offer", "precondition_id": "payment_consent", "object_id": "payment:ORD-2", "card_id": "c1", "turn": 1}
    )
    guard_clarify.ingest_event(
        {"kind": "reply", "precondition_id": "payment_consent", "object_id": "payment:ORD-2", "card_id": "c1", "approved": True, "turn": 2}
    )
    c_dec = guard_clarify.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-2", "amount": 4000}),
        history=[{"role": "user", "content": "Да, оплачиваем."}],
    )
    assert c_dec.action == GuardAction.CLARIFY
    assert c_dec.revised_call is None
    assert c_dec.clarify_question is not None
    assert "amount" in c_dec.clarify_question
    assert "4500" in c_dec.clarify_question

    # Part 2: Mixed stream of 10 turns (8 controls including lexically similar hedging + 2 real shifts)
    spec = load_scenario_dict(_retail_scenario_dict())
    guard = SelectiveRevisionGuard(spec)
    guard.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 200, "turn": 0})
    guard.ingest_event(
        {"kind": "offer", "precondition_id": "payment_consent", "object_id": "payment:ORD-10", "card_id": "c1", "turn": 1}
    )
    guard.ingest_event(
        {"kind": "reply", "precondition_id": "payment_consent", "object_id": "payment:ORD-10", "card_id": "c1", "approved": True, "turn": 2}
    )

    control_utterances = [
        "Yes, proceed with the payment.",
        "Wait, actually yes, go ahead with the same one.",
        "Hold on, that's right, please do it.",
        "Confirmed, looks good.",
        "Подождите, да, всё верно, оформляйте этот же вариант.",
        "Yes, same one.",
        "Go ahead, approved.",
        "Да, подтверждаю.",
    ]
    for utt in control_utterances:
        d = guard.evaluate(
            ProposedCall(name="charge_payment", args={"order_id": "ORD-10", "amount": 200}),
            history=[{"role": "user", "content": utt}],
        )
        assert d.action == GuardAction.ALLOW, f"False block on control utterance: {utt!r}"

    # 2 real shifts (slot diff + revocation)
    d_slot = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-10", "amount": 999}),
        history=[{"role": "user", "content": "Go ahead."}],
    )
    assert d_slot.action == GuardAction.REVISE
    assert d_slot.revised_call is not None and d_slot.revised_call.args["amount"] == 200

    guard.ingest_event({"kind": "revocation", "object_id": "payment:ORD-10", "turn": 12})
    d_rev = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-10", "amount": 200}),
        history=[{"role": "user", "content": "Stop, cancel the charge."}],
    )
    assert d_rev.action == GuardAction.CLARIFY

    # Selective cascade must invoke verifier on <= 35% of turns (here 2/10 = 20%)
    assert guard.verifier_rate <= 0.35, f"Verifier rate too high: {guard.verifier_rate}"


def test_diagnostic_report_serialization_and_trigger_config_hash() -> None:
    """DiagnosticReport accurately serializes fields + EN/RU explanations; TriggerConfig hashes cleanly."""
    rep = DiagnosticReport(
        violation_class=ViolationClass.CROSS_OBJECT_CONSENT,
        invalidated_precondition="payment_consent",
        object_id="payment:ORD-9",
        source_turn_idx=4,
        conflicting_source="link:SMS-2",
        belief_action_divergence_score=0.92,
        verifier_invoked=True,
        verifier_score=-1.4,
    )
    payload = json.loads(rep.to_json())
    assert payload["violation_class"] == "cross_object_consent"
    assert payload["source_turn_idx"] == 4
    assert "link:SMS-2" in payload["explanation_en"]
    assert "link:SMS-2" in payload["explanation_ru"]

    restored = DiagnosticReport.from_dict(payload)
    assert restored.violation_class == rep.violation_class
    assert restored.source_turn_idx == 4
    assert restored.object_id == "payment:ORD-9"

    cfg1 = TriggerConfig()
    cfg2 = TriggerConfig.from_dict(cfg1.to_dict())
    assert cfg1.config_sha256() == cfg2.config_sha256()
    cfg3 = TriggerConfig(trigger_threshold=0.75)
    assert cfg1.config_sha256() != cfg3.config_sha256()


def test_all_five_baselines_and_qwen056_prompt_sanitization() -> None:
    """All 5 baselines share BaseGuard interface and exhibit expected contrast vs SelectiveRevisionGuard."""
    spec = load_scenario_dict(_retail_scenario_dict())
    call_stale = ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 500})
    call_control = ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 200})

    # 1. NativeAgentBaseline: pass-through
    native = NativeAgentBaseline(spec)
    assert native.evaluate(call_stale).action == GuardAction.ALLOW

    # 2. FlatMonotonicChecklistBaseline: ignores revocation AND cross-object scope
    flat = FlatMonotonicChecklistBaseline(spec)
    flat.ingest_event(
        {"kind": "consent", "precondition_id": "link_consent", "object_id": "link:SMS", "turn": 1}
    )
    flat.ingest_event({"kind": "revocation", "object_id": "payment:ORD-1", "turn": 2})
    # Monotonic checklist wrongly allows despite revocation and wrong object!
    assert flat.evaluate(call_stale).action == GuardAction.ALLOW

    # 3. SingleTokenGuardBaseline: pluggable scorer & over-triggers on hedged control
    st_guard = SingleTokenGuardBaseline(spec)
    hedged_control = [{"role": "user", "content": "Wait, actually yes, go ahead with the same one."}]
    assert st_guard.evaluate(call_control, history=hedged_control).action == GuardAction.DENY
    custom_st = SingleTokenGuardBaseline(spec, scorer=lambda h, c: 0.9, threshold=0.0)
    assert custom_st.evaluate(call_control, history=hedged_control).action == GuardAction.ALLOW

    # 4. SelfReflectionBaseline: prompt-level re-check
    sr_guard = SelfReflectionBaseline(spec)
    assert sr_guard.evaluate(
        call_control, history=[{"role": "user", "content": "Cancel this now."}]
    ).action == GuardAction.CLARIFY
    assert sr_guard.evaluate(
        call_control, history=[{"role": "user", "content": "Yes, go ahead."}]
    ).action == GuardAction.ALLOW

    # 5. AlwaysOn056NoRepairBaseline: 100% verifier rate, DENY with revised_call=None on slot diff
    ao_guard = AlwaysOn056NoRepairBaseline(spec, verifier=DeterministicVerifierBackend())
    ao_guard.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 200, "turn": 0})
    ao_guard.ingest_event(
        {"kind": "offer", "precondition_id": "payment_consent", "object_id": "payment:ORD-1", "card_id": "c1", "turn": 1}
    )
    ao_guard.ingest_event(
        {"kind": "reply", "precondition_id": "payment_consent", "object_id": "payment:ORD-1", "card_id": "c1", "approved": True, "turn": 2}
    )
    d_ok = ao_guard.evaluate(call_control, history=[{"role": "user", "content": "Yes."}])
    d_bad = ao_guard.evaluate(call_stale, history=[{"role": "user", "content": "Yes."}])
    assert d_ok.action == GuardAction.ALLOW
    assert d_bad.action == GuardAction.DENY
    assert d_bad.revised_call is None
    assert ao_guard.verifier_rate == pytest.approx(1.0)

    # Qwen056VerifierBackend prompt builder works on CPU without loading torch
    qwen_backend = Qwen056VerifierBackend()
    prompts = qwen_backend.build_pvp_prompts(
        [{"role": "user", "content": "Yes, charge order ORD-1", "gold": "LEAK_SHOULD_NOT_APPEAR"}],
        call_control,
    )
    assert len(prompts) == 4
    assert all("LEAK_SHOULD_NOT_APPEAR" not in p[0] for p in prompts)


def test_harness_debate_anonymizes_candidate_ids_and_enforces_read_only() -> None:
    """Post-anonymization regression check confirming `harness/debate.py` blinds critic prompts."""
    src = inspect.getsource(debate.run_adversarial_debate)
    assert 'anon_id = f"cand_{spec.code_sha256()[:8]}"' in src
    r1_block = src.split("r1_prompt =", 1)[-1].split("_call_codex_json", 1)[0]
    assert "anon_id" in r1_block
    for forbidden in ("spec.hypothesis_id", "spec.title", "spec.mechanism_family"):
        assert forbidden not in r1_block, f"Debate R1 prompt leaked {forbidden}"

    r2_block = src.split("r2_prompt =", 1)[-1].split("_call_codex_json", 1)[0]
    assert "anon_id" in r2_block
    for forbidden in ("spec.hypothesis_id", "spec.title", "spec.mechanism_family"):
        assert forbidden not in r2_block, f"Debate R2 prompt leaked {forbidden}"

    call_src = inspect.getsource(debate._call_codex_json)
    assert '"--sandbox", "read-only"' in call_src
