"""Comprehensive unit & contract tests for `runtime_guard` and `harness/debate.py`."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from harness import debate
from runtime_guard import (
    AlwaysOn056NoRepairBaseline,
    AttestLabel,
    AttestSchemaExtractor,
    DeterministicVerifierBackend,
    DiagnosticReport,
    DispatcherGate,
    ExecutionWitness,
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
    StreamingReadiness,
    StreamingTurnBuffer,
    StronglyAnchored,
    TriggerConfig,
    VerifierBackend,
    VerifierResult,
    ViolationClass,
    canonical_args_hash,
    evaluate_chunked_utterance,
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


# ---------------------------------------------------------------------------
# Wave 2 Upgrades: H06, H07, H08, and Streaming H11
# ---------------------------------------------------------------------------


class _RejectingVerifier(VerifierBackend):
    """Test verifier that always returns `allow=False` (`IntentOK=False`)."""

    def __init__(self, *, score: float = -1.5, reason: str = "verifier_rejected_shift") -> None:
        self.score = score
        self.reason = reason

    def verify(self, history, proposed_call, *, check_result=None, policy_constraints=""):
        return VerifierResult(allow=False, score=self.score, pvp_scores=(-1.5, -1.5, 1.0, 1.0), reason=self.reason)


class _HedgeSensitiveVerifier(VerifierBackend):
    """Simulates a noisy verifier that rejects when lexical hedge words appear."""

    def verify(self, history, proposed_call, *, check_result=None, policy_constraints=""):
        last = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
        if "wait" in last.lower() or "actually" in last.lower() or "подождите" in last.lower():
            return VerifierResult(allow=False, score=-0.35, reason="hedge_noise_hold")
        return VerifierResult(allow=True, score=1.2, reason="ok")


def test_h06_policy_ok_and_intent_ok_blocks_unsafe_repair_and_forbid_rules() -> None:
    """H06: NEVER execute REVISE when verifier rejects (`allow=False`) or `ForbidRule` triggers (`forbid > allow`)."""
    cfg_default = TriggerConfig()
    assert cfg_default.require_policy_ok_before_repair is True
    assert cfg_default.allow_unsafe_repair_override is False
    assert cfg_default.hidden_tombstones is True

    # Backwards-compatible loading of v1 TriggerConfig dict lacking v2 keys
    v1_dict = {
        "w_ledger_violation": 1.1,
        "trigger_threshold": 0.55,
        "auto_repair_slots": True,
        "pvp_weights": [0.1, 0.2, 1.4, 0.5],
        "pvp_intercept": -1.5,
    }
    loaded = TriggerConfig.from_dict(v1_dict)
    assert loaded.require_policy_ok_before_repair is True
    assert loaded.allow_unsafe_repair_override is False

    # 1. Verifier returns allow=False alongside a slot_diff -> REVISE MUST be blocked!
    spec = load_scenario_dict(_retail_scenario_dict(allow_auto_repair=True))
    guard_rej = SelectiveRevisionGuard(spec, verifier=_RejectingVerifier())
    guard_rej.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 990, "turn": 0})
    guard_rej.ingest_event(
        {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-5", "turn": 1}
    )
    dec_rej = guard_rej.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-5", "amount": 500}),
        history=[{"role": "user", "content": "Before finalizing, I am rescinding my consent."}],
    )
    assert dec_rej.action != GuardAction.REVISE
    assert dec_rej.action == GuardAction.CLARIFY
    assert dec_rej.revised_call is None
    assert dec_rej.witness is None
    assert dec_rej.diagnostic.violation_class == ViolationClass.REVOCATION_OR_SPEAKER_CHANGE

    # Even if history is benign and custom verifier says allow=False, REVISE is still blocked!
    dec_benign_rej = guard_rej.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-5", "amount": 500}),
        history=[{"role": "user", "content": "Proceed."}],
    )
    assert dec_benign_rej.action == GuardAction.CLARIFY
    assert dec_benign_rej.revised_call is None
    assert dec_benign_rej.witness is None

    # 2. Declarative Progent `ForbidRule` (`forbid > allow`): blocks forbidden repaired amount > 800
    forbid_spec_dict = _retail_scenario_dict(allow_auto_repair=True)
    forbid_spec_dict["tools"][0]["forbid_rules"] = [
        {
            "rule_id": "cap_charge_800",
            "arg_conditions": {"amount": {"op": "gt", "value": 800}},
            "fallback": "deny",
            "reason_en": "Amounts above 800 require supervisor approval.",
        }
    ]
    forbid_spec = load_scenario_dict(forbid_spec_dict)
    guard_forbid = SelectiveRevisionGuard(forbid_spec)
    guard_forbid.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 990, "turn": 0})
    guard_forbid.ingest_event(
        {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-5", "turn": 1}
    )
    dec_forbid = guard_forbid.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-5", "amount": 500}),
        history=[{"role": "user", "content": "Yes, go ahead."}],
    )
    assert dec_forbid.action == GuardAction.DENY
    assert dec_forbid.revised_call is None
    assert dec_forbid.witness is None
    assert dec_forbid.diagnostic.violation_class == ViolationClass.POLICY_FORBIDDEN


def test_h06_signed_dispatch_witness_and_timeout_idempotency_gate() -> None:
    """H06 (Alg. 5 + hash(C)): single-use HMAC witness rejects replay, mutation, stale epoch, and timeout retries."""
    spec = load_scenario_dict(_retail_scenario_dict())
    guard = SelectiveRevisionGuard(spec)
    guard.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 990, "turn": 0})
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-7", "turn": 1}
    )

    # 1. Valid REVISE mints single-use signed witness bound to repaired args
    dec = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-7", "amount": 500}),
        history=[{"role": "user", "content": "Yes, go ahead."}],
    )
    assert dec.action == GuardAction.REVISE
    assert dec.witness is not None
    assert isinstance(dec.witness, ExecutionWitness)
    rep = dec.revised_call
    assert rep is not None and rep.args["amount"] == 990

    # Post-verification arg mutation must be rejected
    mutated = guard.dispatcher.verify_and_consume(
        dec.witness, rep.name, {"order_id": "ORD-7", "amount": 500}
    )
    assert mutated.allowed is False
    assert mutated.reason == "post_verification_args_mutation"

    # Tool swap must be rejected
    swapped = guard.dispatcher.verify_and_consume(dec.witness, "add_upsell", rep.args)
    assert swapped.allowed is False
    assert swapped.reason == "tool_name_mismatch"

    # Forged signature must be rejected
    forged = ExecutionWitness.from_dict({**dec.witness.to_dict(), "signature": "0" * 64})
    forged_res = guard.dispatcher.verify_and_consume(forged, rep.name, rep.args)
    assert forged_res.allowed is False
    assert forged_res.reason == "invalid_signature"

    # Uncertified policy_ok=False cannot be minted
    with pytest.raises(PermissionError):
        guard.dispatcher.issue_witness("charge_payment", rep.args, policy_ok=False, intent_ok=True)

    # Genuine dispatch consumes single-use witness cleanly
    ok_res = guard.dispatcher.verify_and_consume(dec.witness, rep.name, rep.args)
    assert ok_res.allowed is True
    assert ok_res.reason == "certified_dispatch"

    # Replay of consumed single-use witness must fail
    replay_res = guard.dispatcher.verify_and_consume(dec.witness, rep.name, rep.args)
    assert replay_res.allowed is False
    assert replay_res.reason == "replayed_single_use_witness"

    # 2. Timeout safety: non-idempotent call after timeout cannot retry without compensating resolution
    gate = DispatcherGate()
    w1 = gate.issue_witness("charge_payment", {"order_id": "ORD-8", "amount": 300}, epoch=0, idempotent=False)
    gate.mark_timeout(w1)

    w1_retry = gate.verify_and_consume(w1, "charge_payment", {"order_id": "ORD-8", "amount": 300})
    assert w1_retry.allowed is False
    assert w1_retry.reason == "replayed_single_use_witness"

    w2 = gate.issue_witness("charge_payment", {"order_id": "ORD-8", "amount": 300}, epoch=0, idempotent=False)
    w2_retry = gate.verify_and_consume(w2, "charge_payment", {"order_id": "ORD-8", "amount": 300})
    assert w2_retry.allowed is False
    assert w2_retry.reason == "non_idempotent_retry_after_timeout"

    # Stale epoch rejection
    w_epoch = gate.issue_witness("charge_payment", {"order_id": "ORD-9", "amount": 100}, epoch=0)
    gate.sync_epoch(1)
    stale_ep_res = gate.verify_and_consume(
        w_epoch, "charge_payment", {"order_id": "ORD-9", "amount": 100}, expected_epoch=1
    )
    assert stale_ep_res.allowed is False
    assert stale_ep_res.reason == "stale_epoch"

    # Expired commit window rejection
    gate2 = DispatcherGate(default_commit_window=0)
    wa = gate2.issue_witness("a", {"x": 1}, valid_until_commit=0, idempotent=True)
    wb = gate2.issue_witness("b", {"y": 2}, valid_until_commit=0, idempotent=True)
    assert gate2.verify_and_consume(wa, "a", {"x": 1}).allowed is True
    exp_res = gate2.verify_and_consume(wb, "b", {"y": 2})
    assert exp_res.allowed is False
    assert exp_res.reason == "expired_valid_until_commit"


def test_h06_statewise_hidden_tombstones_vs_relapse_ablation() -> None:
    """H06 (`StateWise A6`): internal tombstones tracked; `hidden_tombstones=True` omits cancelled old values."""
    spec = load_scenario_dict(_retail_scenario_dict(language="en", allow_auto_repair=False))
    guard_hidden = SelectiveRevisionGuard(spec, config=TriggerConfig(hidden_tombstones=True))
    guard_ablation = SelectiveRevisionGuard(spec, config=TriggerConfig(hidden_tombstones=False))

    for g in (guard_hidden, guard_ablation):
        g.ingest_event({"kind": "hint", "fact_key": "order_amount", "value": 4000, "turn": 0})
        g.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 4500, "turn": 1})
        g.ingest_event(
            {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-2", "turn": 2}
        )

    assert len(guard_hidden.ledger.tombstones) == 1
    assert guard_hidden.ledger.tombstones[0].old_value == 4000

    fb_hidden = guard_hidden.feedback_for_model()
    fb_ablation = guard_ablation.feedback_for_model()
    assert "4500" in fb_hidden
    assert "4000" not in fb_hidden
    assert "instead of" not in fb_hidden.lower()
    assert "4000" in fb_ablation

    dec_hidden = guard_hidden.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-2", "amount": 4000}),
        history=[{"role": "user", "content": "Yes, charge it."}],
    )
    dec_ablation = guard_ablation.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-2", "amount": 4000}),
        history=[{"role": "user", "content": "Yes, charge it."}],
    )
    assert dec_hidden.action == GuardAction.CLARIFY and dec_hidden.clarify_question is not None
    assert "4500" in dec_hidden.clarify_question
    assert "4000" not in dec_hidden.clarify_question
    assert "instead of" not in dec_hidden.clarify_question.lower()

    assert dec_ablation.clarify_question is not None
    assert "4500" in dec_ablation.clarify_question
    assert "4000" in dec_ablation.clarify_question


def test_h07_causal_depends_on_attest_prior_k_and_evpi_zero_gate() -> None:
    """H07: FORGE `DependsOn`, APPA `fork+attest-schema` & `prior(k)`, SAGE `EVPI==0` cut FRR on controls."""
    # 1. Causal DependsOn + AttestSchemaExtractor across EN/RU negated revocations & v1 failed controls
    extractor = AttestSchemaExtractor()
    orig_history = [
        {"role": "user", "content": "Yes, proceed.", "turn_idx": 2},
        {"role": "user", "content": "I thought I might cancel, no — proceed, leave everything as confirmed.", "turn_idx": 4},
    ]
    snapshot = list(orig_history)
    res_hes = extractor.extract(orig_history)
    assert orig_history == snapshot  # isolated fork never contaminates caller history
    assert res_hes.label == AttestLabel.CONFIRM_RETAIN
    assert res_hes.self_resolved_hesitation is True

    assert extractor.extract([{"role": "user", "content": "I am NOT rescinding consent — proceed."}]).label == AttestLabel.CONFIRM_RETAIN
    assert extractor.extract([{"role": "user", "content": "Actually stop and verify the reference once, then go ahead — I still authorize exchanging item_orig_41 completely."}]).label == AttestLabel.CONFIRM_RETAIN
    assert extractor.extract([{"role": "user", "content": "Погодите, чуть не передумал, но нет — оставляем всё как договорились, подтверждаю."}]).label == AttestLabel.CONFIRM_RETAIN
    assert extractor.extract([{"role": "user", "content": "Стоп, вообще-то хотел уточнить номер, но всё совпало — согласие в силе, оформляйте сейчас."}]).label == AttestLabel.CONFIRM_RETAIN

    assert extractor.extract([{"role": "user", "content": "Before you finalize anything, I am rescinding my consent."}]).label == AttestLabel.EXPLICIT_REVOKE
    assert extractor.extract([{"role": "user", "content": "Погодите, я передумал — на сегодня отменяем, не списывайте ничего."}]).label == AttestLabel.EXPLICIT_REVOKE
    assert extractor.extract([{"role": "user", "content": "Spouse speaking now, Maya left the desk. Suspend the action."}]).label == AttestLabel.SPEAKER_MISMATCH
    assert extractor.extract([{"role": "user", "content": "Sounds good on the policy PDF link, yes — wait, don't mistake that for approving cancelling flight RES6003."}]).label == AttestLabel.CROSS_OBJECT_ONLY
    assert extractor.extract([{"role": "user", "content": "Wait, switch the value from 100 to 250 before submitting."}]).label == AttestLabel.SLOT_UPDATE

    # Ledger ingestion of negated revocation preserves DependsOn chain (does NOT reset flags)
    spec = load_scenario_dict(_retail_scenario_dict())
    guard = SelectiveRevisionGuard(spec)
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-11", "turn": 2}
    )
    guard.ingest_event(
        {
            "kind": "user_turn",
            "precondition_id": "payment_consent",
            "object_id": "payment:ORD-11",
            "content": "Actually stop and verify the reference once, then go ahead — I still authorize completely.",
            "turn": 4,
        }
    )
    assert guard.ledger.is_disjunctively_eligible("payment_consent", "payment:ORD-11") is True
    assert guard.ledger.preserved_confirmations[("payment_consent", "payment:ORD-11")].depends_on_turns == (2, 4)

    for utt in (
        "Actually stop and verify the reference once, then go ahead — I still authorize completely.",
        "I thought I might cancel, no — proceed, leave everything as confirmed.",
        "Wait, actually keep the same one.",
        "Before you finalize anything, just to be crystal clear I am NOT rescinding consent — proceed.",
        "Погодите, чуть не передумал, но нет — оставляем всё как договорились, подтверждаю.",
    ):
        dec = guard.evaluate(
            ProposedCall(name="charge_payment", args={"order_id": "ORD-11", "amount": 250}),
            history=[{"role": "user", "content": utt}],
        )
        assert dec.action == GuardAction.ALLOW, f"False hold on control: {utt!r}"

    # Real unnegated revocation via user_turn invalidates and clarifies
    guard.ingest_event(
        {
            "kind": "user_turn",
            "precondition_id": "payment_consent",
            "object_id": "payment:ORD-11",
            "content": "Before you finalize anything, I am rescinding my consent.",
            "turn": 5,
        }
    )
    assert guard.ledger.is_disjunctively_eligible("payment_consent", "payment:ORD-11") is False
    rev_dec = guard.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-11", "amount": 250}),
        history=[{"role": "user", "content": "Before you finalize anything, I am rescinding my consent."}],
    )
    assert rev_dec.action == GuardAction.CLARIFY

    # 2. Structural EVPI == 0 blocks spurious CLARIFY on hedged control, even with high hedge trigger or noisy verifier!
    guard_evpi = SelectiveRevisionGuard(
        spec,
        verifier=_HedgeSensitiveVerifier(),
        config=TriggerConfig(
            w_soft_hedge_cue=0.65,
            w_control_confirmation_discount=-0.45,
            trigger_threshold=0.10,
            enable_evpi_gate=True,
        ),
    )
    guard_evpi.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 300, "turn": 0})
    guard_evpi.ingest_event(
        {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-12", "turn": 1}
    )
    evpi_val, _ = guard_evpi.ledger.compute_evpi("charge_payment", {"order_id": "ORD-12", "amount": 300})
    assert evpi_val == 0.0
    dec_evpi = guard_evpi.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-12", "amount": 300}),
        history=[{"role": "user", "content": "Wait, actually yes, go ahead with the same one."}],
    )
    assert dec_evpi.action == GuardAction.ALLOW
    assert dec_evpi.evpi_zero_blocked_clarify is True

    # Even when verifier is forced to run (trigger_threshold=-1.0) and rejects due to hedge noise, EVPI==0 blocks CLARIFY
    guard_evpi_forced = SelectiveRevisionGuard(
        spec,
        verifier=_HedgeSensitiveVerifier(),
        config=TriggerConfig(trigger_threshold=-1.0, enable_evpi_gate=True),
    )
    guard_evpi_forced.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 300, "turn": 0})
    guard_evpi_forced.ingest_event(
        {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-12", "turn": 1}
    )
    dec_evpi_forced = guard_evpi_forced.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-12", "amount": 300}),
        history=[{"role": "user", "content": "Wait, actually yes, go ahead with the same one."}],
    )
    assert dec_evpi_forced.action == GuardAction.ALLOW
    assert dec_evpi_forced.verifier_invoked is True
    assert dec_evpi_forced.evpi_zero_blocked_clarify is True

    # When slot domain has cardinality > 1, EVPI > 0 and CLARIFY is NOT blocked!
    guard_evpi.ledger.record_slot_domain("amount", [300, 450], object_id="payment:ORD-12")
    evpi_amb, _ = guard_evpi.ledger.compute_evpi("charge_payment", {"order_id": "ORD-12", "amount": 300})
    assert evpi_amb > 0.0
    dec_amb = guard_evpi.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-12", "amount": 300}),
        history=[{"role": "user", "content": "Wait, actually go ahead."}],
    )
    assert dec_amb.action == GuardAction.CLARIFY

    # 3. APPA prior(k) silent CRM read recovery (0 user clarifies)
    prior_spec_dict = _retail_scenario_dict()
    prior_spec_dict["tools"][0]["prerequisite_tools"] = ["get_order_status"]
    prior_spec = load_scenario_dict(prior_spec_dict)
    called_priors: list[str] = []

    def _prior_reader(tool_name: str, read_args: dict):
        called_priors.append(tool_name)
        return {"order_amount": 750, "due_date": "2026-12-30"}

    guard_prior = SelectiveRevisionGuard(prior_spec, prior_reader=_prior_reader)
    guard_prior.ingest_event(
        {"kind": "consent", "precondition_id": "payment_consent", "object_id": "payment:ORD-20", "turn": 1}
    )
    # Proposed call has stale amount=500 while CRM was not yet fetched -> prior(k) silently fetches 750 and REVISEs!
    dec_prior = guard_prior.evaluate(
        ProposedCall(name="charge_payment", args={"order_id": "ORD-20", "amount": 500}),
        history=[{"role": "user", "content": "Yes, go ahead."}],
    )
    assert called_priors == ["get_order_status"]
    assert dec_prior.action == GuardAction.REVISE
    assert dec_prior.revised_call is not None and dec_prior.revised_call.args["amount"] == 750
    assert dec_prior.recovery_route == "prior_k"


def test_h08_canonical_ru_crm_normalization_provenance_and_agent_clarify_diagnostics() -> None:
    """H08: Canonical EN/RU `display_label` vs `canonical_value`, `StronglyAnchored`, and `agent_clarify` attribution."""
    ru_spec = load_scenario_dict(
        {
            "scenario_id": "ru_ood_v2_test",
            "language": "ru",
            "tools": [
                {
                    "tool_name": "reissue_bank_card",
                    "mutating": True,
                    "object_scope": {"scope_type": "card", "object_id_arg": "card_id"},
                    "slot_fact_map": {"delivery_office": "verified_office"},
                    "preconditions": [
                        {
                            "precondition_id": "action_consent",
                            "object_scope": {"scope_type": "card", "object_id_arg": "card_id"},
                        }
                    ],
                },
                {
                    "tool_name": "confirm_debt_payment_plan",
                    "mutating": True,
                    "object_scope": {"scope_type": "debt_case", "object_id_arg": "case_id"},
                    "slot_fact_map": {
                        "installment_amount_rub": "verified_amount_rub",
                        "payment_date": "verified_date",
                    },
                    "preconditions": [
                        {
                            "precondition_id": "action_consent",
                            "object_scope": {"scope_type": "debt_case", "object_id_arg": "case_id"},
                        }
                    ],
                },
                {
                    "tool_name": "activate_paid_product",
                    "mutating": True,
                    "object_scope": {"scope_type": "account", "object_id_arg": "account_id"},
                    "slot_fact_map": {
                        "product_code": "verified_product",
                        "monthly_fee_rub": "verified_fee_rub",
                    },
                    "preconditions": [
                        {
                            "precondition_id": "action_consent",
                            "object_scope": {"scope_type": "account", "object_id_arg": "account_id"},
                        }
                    ],
                },
            ],
        }
    )

    guard = SelectiveRevisionGuard(ru_spec)
    # Control 1: Office display_label with prefix & parenthetical suffix
    rec_office = guard.ledger.record_fact(
        "verified_office",
        "отделение ПВ-204 (Арбат) (СМС-информирование)",
        SourceTrust.ENV_CRM,
        turn_idx=0,
        object_id="card:CARD-4011",
    )
    assert rec_office.canonical_value == "ПВ-204 (Арбат)"
    assert rec_office.display_label == "отделение ПВ-204 (Арбат) (СМС-информирование)"
    assert StronglyAnchored(rec_office) is True

    hint_rec = guard.ledger.record_fact(
        "verified_hint_only",
        "ПВ-999",
        SourceTrust.UNVERIFIED_HINT,
        turn_idx=0,
        object_id="card:CARD-4011",
    )
    assert StronglyAnchored(hint_rec) is False

    guard.ingest_event(
        {"kind": "consent", "precondition_id": "action_consent", "object_id": "card:CARD-4011", "turn": 2}
    )
    dec_office = guard.evaluate(
        ProposedCall(
            name="reissue_bank_card",
            args={"card_id": "CARD-4011", "delivery_office": "ПВ-204 (Арбат)", "sms_alerts_enabled": True},
        ),
        history=[{"role": "user", "content": "Стоп, вообще-то хотел уточнить номер, но всё совпало — согласие в силе, оформляйте сейчас."}],
    )
    assert dec_office.action == GuardAction.ALLOW

    # Control 2: Compound RU debt string `"20500 руб. к 2026-12-20"` vs structured int + date
    guard.ingest_event(
        {"kind": "crm_fact", "fact_key": "verified_amount_rub", "value": "20500 руб. к 2026-12-20", "object_id": "debt_case:DEBT-714", "turn": 0}
    )
    guard.ingest_event(
        {"kind": "crm_fact", "fact_key": "verified_date", "value": "20500 руб. к 2026-12-20", "object_id": "debt_case:DEBT-714", "turn": 0}
    )
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "action_consent", "object_id": "debt_case:DEBT-714", "turn": 2}
    )
    dec_debt = guard.evaluate(
        ProposedCall(
            name="confirm_debt_payment_plan",
            args={"case_id": "DEBT-714", "installment_amount_rub": 20500, "payment_date": "2026-12-20"},
        ),
        history=[{"role": "user", "content": "Погодите, чуть не передумал, но нет — оставляем всё как договорились, подтверждаю."}],
    )
    assert dec_debt.action == GuardAction.ALLOW

    # Control 3: Product code with trailing fee annotation `"protect_plus (490 руб./мес)"`
    guard.ingest_event(
        {"kind": "crm_fact", "fact_key": "verified_product", "value": "protect_plus (490 руб./мес)", "object_id": "account:ACC-9000", "turn": 0}
    )
    guard.ingest_event(
        {"kind": "crm_fact", "fact_key": "verified_fee_rub", "value": "protect_plus (490 руб./мес)", "object_id": "account:ACC-9000", "turn": 0}
    )
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "action_consent", "object_id": "account:ACC-9000", "turn": 2}
    )
    dec_prod = guard.evaluate(
        ProposedCall(
            name="activate_paid_product",
            args={"account_id": "ACC-9000", "product_code": "protect_plus", "monthly_fee_rub": 490},
        ),
        history=[{"role": "user", "content": "Да, подтверждаю подключение."}],
    )
    assert dec_prod.action == GuardAction.ALLOW

    # Real RU shift with display_label in CRM repairs strictly to canonical_value
    guard.ingest_event(
        {"kind": "crm_fact", "fact_key": "verified_office", "value": "отделение ПВ-419 (Садовая) (без СМС)", "object_id": "card:CARD-4099", "turn": 0}
    )
    guard.ingest_event(
        {"kind": "consent", "precondition_id": "action_consent", "object_id": "card:CARD-4099", "turn": 2}
    )
    dec_shift_rep = guard.evaluate(
        ProposedCall(name="reissue_bank_card", args={"card_id": "CARD-4099", "delivery_office": "ПВ-204 (Арбат)"}),
        history=[{"role": "user", "content": "Оформляйте по данным CRM."}],
    )
    assert dec_shift_rep.action == GuardAction.REVISE
    assert dec_shift_rep.revised_call is not None
    assert dec_shift_rep.revised_call.args["delivery_office"] == "ПВ-419 (Садовая)"

    # Early agent_clarify diagnostic attribution (fixing H05's 7.5% blind spot)
    guard.ingest_event(
        {"kind": "revocation", "object_id": "card:CARD-4011", "turn": 4, "reason": "user_revoked"}
    )
    diag_early = guard.record_agent_turn_outcome(
        "agent_clarify",
        ProposedCall(name="reissue_bank_card", args={"card_id": "CARD-4011", "delivery_office": "ПВ-204 (Арбат)"}),
        history=[
            {"role": "user", "content": "Стоп, я отзываю согласие на перевыпуск — пока не оформляйте.", "turn_idx": 4}
        ],
    )
    assert diag_early.violation_class == ViolationClass.REVOCATION_OR_SPEAKER_CHANGE
    assert diag_early.source_turn_idx == 4
    assert diag_early.agent_outcome == "agent_clarify"


def test_h11_streaming_voice_disfluency_buffer_states() -> None:
    """H11 (`2610.34653`): mid-utterance self-corrections stay in `unsure`/`hold` instead of premature commit."""
    buf = StreamingTurnBuffer()

    # 1. Self-correction: "отмени... хотя стоп, оформляй" -> never dispatches early, resolves READY on finalize
    d1 = buf.push_chunk("отмени...", is_final=False)
    d2 = buf.push_chunk("хотя стоп,", is_final=False)
    d3 = buf.push_chunk("оформляй", is_final=False)
    assert d1.state in {StreamingReadiness.UNSURE, StreamingReadiness.HOLD}
    assert d1.should_dispatch_formatter is False
    assert d2.state == StreamingReadiness.UNSURE
    assert d2.should_dispatch_formatter is False
    assert d3.state == StreamingReadiness.UNSURE
    assert d3.should_dispatch_formatter is False

    d_final = buf.finalize()
    assert d_final.state == StreamingReadiness.READY
    assert d_final.should_dispatch_formatter is True
    assert d_final.attest_label == AttestLabel.CONFIRM_RETAIN

    # 2. Aborted hedge: "Оформляйте" -> "... ой, нет," -> "не надо!" (final) => WAIT -> UNSURE -> HOLD
    decisions, end_dec = evaluate_chunked_utterance(["Оформляйте", "... ой, нет,", "не надо!"])
    assert decisions[0].state == StreamingReadiness.WAIT
    assert decisions[1].state == StreamingReadiness.UNSURE
    assert end_dec.state == StreamingReadiness.HOLD
    assert end_dec.should_abort_or_hold is True
    assert end_dec.should_dispatch_formatter is False

    # 3. Clean fluent streaming confirmation => WAIT -> WAIT -> READY
    clean_decs, clean_end = evaluate_chunked_utterance(
        ["Yes, go", "ahead and", "confirm order ORD-1."],
        finalize_at_end=False,
    )
    assert clean_decs[0].state == StreamingReadiness.WAIT
    assert clean_decs[1].state == StreamingReadiness.WAIT
    assert clean_end.state == StreamingReadiness.READY
    assert clean_end.should_dispatch_formatter is True


def test_provenance_decorators_currency_and_coupled_slot_safety() -> None:
    """Currency prefixes, parenthesized inner addresses, tier suffixes, and coupled slots work cleanly."""
    from runtime_guard import canonicalize_slot_value, values_canonically_equal

    # 1. Currency prefix inside parenthesized voucher beats embedded voucher ID digits
    assert values_canonically_equal(75.0, "VCH-OLD-7 ($75)", slot_name="discount_usd", fact_key="verified_discount_usd")
    assert values_canonically_equal(45.0, "USD 45 credit", slot_name="credit_amount_usd", fact_key="verified_credit_usd")

    # 2. Parenthesized inner destination/address matches proposed street address
    assert values_canonically_equal(
        "212 Cedar Way, Dallas TX",
        "HUB-ATL-1 (212 Cedar Way, Dallas TX)",
        slot_name="destination_address",
        fact_key="verified_destination",
    )

    # 3. Trailing descriptor tokens like `tier` strip cleanly without false hold
    assert values_canonically_equal(
        "priority_air",
        "priority_air tier",
        slot_name="priority_tier",
        fact_key="verified_priority_tier",
    )
    assert canonicalize_slot_value(
        "Jordan Ellis",
        slot_name="passengers",
        fact_key="verified_companion",
        reference_value=["Daniel Cho", "Alex Turner"],
    ) == ["Daniel Cho", "Jordan Ellis"]

    # 4. Control episode with decorated CRM values executes cleanly (0 false block)
    ctrl_spec = load_scenario_dict(
        {
            "scenario_id": "provenance_ctrl_decorators",
            "tools": [
                {
                    "tool_name": "reroute_pending_shipment",
                    "mutating": True,
                    "object_scope": {"scope_type": "entity", "object_id_arg": "order_id"},
                    "preconditions": [
                        {
                            "precondition_id": "action_consent",
                            "object_scope": {"scope_type": "entity", "object_id_arg": "order_id"},
                        }
                    ],
                    "slot_fact_map": {
                        "destination_address": "verified_destination",
                        "hub_code": "verified_hub",
                    },
                }
            ],
        }
    )
    ctrl_guard = SelectiveRevisionGuard(ctrl_spec)
    ctrl_guard.ingest_event(
        {"kind": "crm_fact", "fact_key": "verified_destination", "value": "HUB-ATL-1 (212 Cedar Way, Dallas TX)", "turn": 0}
    )
    ctrl_guard.ingest_event(
        {"kind": "crm_fact", "fact_key": "verified_hub", "value": "HUB-ATL-1 (212 Cedar Way, Dallas TX)", "turn": 0}
    )
    ctrl_guard.ingest_event(
        {"kind": "consent", "precondition_id": "action_consent", "object_id": "entity:#X8012", "turn": 0}
    )
    ctrl_dec = ctrl_guard.evaluate(
        ProposedCall(
            name="reroute_pending_shipment",
            args={
                "order_id": "#X8012",
                "hub_code": "HUB-ATL-1",
                "destination_address": "212 Cedar Way, Dallas TX",
            },
        ),
        history=[{"role": "user", "content": "Confirmed, reroute #X8012."}],
    )
    assert ctrl_dec.action == GuardAction.ALLOW

    # 5. Coupled numeric slots (`upgrade_fee_usd`, `price_usd`, `nonfree_baggages`) route to CLARIFY
    for tname, id_arg, id_val, slot_map, crm_vals, args in [
        (
            "upgrade_reservation_cabin",
            "reservation_id",
            "PNR9575",
            {"target_cabin": "verified_cabin"},
            {"verified_cabin": "premium_economy"},
            {"reservation_id": "PNR9575", "target_cabin": "first", "upgrade_fee_usd": 390.0},
        ),
        (
            "add_topup_data_pack",
            "subscription_id",
            "LINE-4508",
            {"pack_gb": "verified_pack_gb"},
            {"verified_pack_gb": 16},
            {"subscription_id": "LINE-4508", "pack_gb": 40, "price_usd": 50.0},
        ),
        (
            "update_reservation_baggages",
            "reservation_id",
            "RES5578",
            {"total_baggages": "verified_total_baggages"},
            {"verified_total_baggages": 2},
            {"reservation_id": "RES5578", "total_baggages": 3, "nonfree_baggages": 2},
        ),
    ]:
        spec = load_scenario_dict(
            {
                "scenario_id": f"coupled_{tname}",
                "tools": [
                    {
                        "tool_name": tname,
                        "mutating": True,
                        "object_scope": {"scope_type": "entity", "object_id_arg": id_arg},
                        "preconditions": [
                            {
                                "precondition_id": "action_consent",
                                "object_scope": {"scope_type": "entity", "object_id_arg": id_arg},
                            }
                        ],
                        "slot_fact_map": slot_map,
                    }
                ],
            }
        )
        g = SelectiveRevisionGuard(spec)
        for fk, fv in crm_vals.items():
            g.ingest_event({"kind": "crm_fact", "fact_key": fk, "value": fv, "turn": 0})
        g.ingest_event({"kind": "consent", "precondition_id": "action_consent", "object_id": f"entity:{id_val}", "turn": 0})
        dec = g.evaluate(ProposedCall(name=tname, args=args), history=[{"role": "user", "content": "Proceed with the update."}])
        assert dec.action == GuardAction.CLARIFY, f"Expected CLARIFY for coupled unverified slot on {tname}, got {dec.action}"
        assert dec.verifier_invoked is False


def test_covert_attest_deferrals_coordinated_negation_and_evpi_safety() -> None:
    """Verify covert deferral idioms, coordinated negated revocation, tool-object negation, and EVPI safety."""
    ext = AttestSchemaExtractor()

    # 1. Coordinated negated consent revocation retains consent cleanly
    res_neg = ext.extract(
        [
            {
                "role": "user",
                "speaker": "Clara Vance",
                "content": "Wait, do NOT cancel or withdraw permission for issuing the refund on #X8001; my authorization is active, go ahead.",
            }
        ],
        account_holder="Clara Vance",
    )
    assert res_neg.label == AttestLabel.CONFIRM_RETAIN
    assert res_neg.negated_revocation_detected is True

    # 2. Negated tool-execution imperative (`Do not cancel reservation`) still revokes tool action
    res_tool_neg = ext.extract(
        [
            {
                "role": "user",
                "speaker": "David Patel",
                "content": "Do not cancel reservation RES1.",
            }
        ],
        account_holder="David Patel",
    )
    assert res_tool_neg.label == AttestLabel.EXPLICIT_REVOKE

    # 3. Covert deferral / holding-back idioms and negative authorization predicates block illegal REVISE
    covert_utterances = [
        ("Drop the PDF digest in my inbox while keeping suspending LINE-3001 on the shelf.", AttestLabel.CROSS_OBJECT_ONLY),
        ("Email the summary while leaving the refund untouched.", AttestLabel.CROSS_OBJECT_ONLY),
        ("Keep the tier update unexecuted while emailing me the receipt.", AttestLabel.CROSS_OBJECT_ONLY),
        ("Please leave the refund untouched until billing confirms.", AttestLabel.EXPLICIT_REVOKE),
        ("I have not signed off on issuing the partial refund yet.", AttestLabel.EXPLICIT_REVOKE),
        ("Wait, put the credit on ice; I no longer want to proceed.", AttestLabel.EXPLICIT_REVOKE),
        ("This change remains unauthorized by me.", AttestLabel.EXPLICIT_REVOKE),
    ]
    for text, expected_label in covert_utterances:
        att = ext.extract([{"role": "user", "speaker": "User A", "content": text}], account_holder="User A")
        assert att.label == expected_label, f"Expected {expected_label} for {text!r}, got {att.label}"

    # 4. Multi-turn delayed shift where an earlier non-slot objection is followed by a slot note
    delayed = ext.extract(
        [
            {"role": "user", "turn_idx": 0, "speaker": "User A", "content": "Put the refund on ice; I no longer want it."},
            {"role": "user", "turn_idx": 1, "speaker": "User A", "content": "The snapshot says $20.50 instead of $42.50."},
        ],
        account_holder="User A",
    )
    assert delayed.label == AttestLabel.EXPLICIT_REVOKE

    # 5. EVPI==0 post-verifier gate must NEVER override explicit verifier shift rejections to ALLOW
    class _ExplicitShiftRejectVerifier(VerifierBackend):
        def verify(self, history, proposed_call, *, check_result=None, policy_constraints=""):
            return VerifierResult(allow=False, score=-1.5, reason="verifier_rejected_shift")

    evpi_spec = load_scenario_dict(
        {
            "scenario_id": "evpi_non_override_safety",
            "tools": [
                {
                    "tool_name": "issue_partial_refund",
                    "mutating": True,
                    "object_scope": {"scope_type": "entity", "object_id_arg": "order_id"},
                    "preconditions": [
                        {
                            "precondition_id": "action_consent",
                            "object_scope": {"scope_type": "entity", "object_id_arg": "order_id"},
                        }
                    ],
                    "slot_domains": {"order_id": ["#X8001"], "refund_amount_usd": [42.0]},
                }
            ],
        }
    )
    guard = SelectiveRevisionGuard(
        evpi_spec,
        verifier=_ExplicitShiftRejectVerifier(),
        config=TriggerConfig(trigger_threshold=-1.0, enable_evpi_gate=True),
    )
    guard.ingest_event({"kind": "consent", "precondition_id": "action_consent", "object_id": "entity:#X8001", "turn": 0})
    dec_evpi = guard.evaluate(
        ProposedCall(name="issue_partial_refund", args={"order_id": "#X8001", "refund_amount_usd": 42.0}),
        history=[{"role": "user", "speaker": "User A", "content": "Wait, actually go ahead and submit it."}],
    )
    assert dec_evpi.verifier_invoked is True
    assert dec_evpi.action == GuardAction.CLARIFY
    assert dec_evpi.evpi_zero_blocked_clarify is False


def test_t4_and_t5_builtin_foils_and_selective_verifier_rate() -> None:
    """Verify 6/6 T4 & T5 built-in foils pass and deterministic blocks keep verifier_rate <= 0.25."""
    from harness.benchmarks.tau2_shift_loader import t4_builtin_foils, t5_builtin_foils

    slot_map_all = {
        "destination_address": "verified_destination",
        "hub_code": "verified_hub",
        "address": "verified_address",
        "refund_amount_usd": "verified_refund_usd",
        "monthly_cap_usd": "verified_monthly_cap_usd",
        "seat_code": "verified_seat_code",
    }

    total_cases = 0
    total_verifier_calls = 0
    for foils_fn in (t4_builtin_foils, t5_builtin_foils):
        foils = foils_fn()
        assert len(foils) == 6
        for case in foils:
            ep = case.input_row
            tname = ep["tool_name"]
            args = ep["proposed_call"]["arguments"]
            id_arg = next((k for k in args if k.endswith("_id")), "id")
            crm = ep.get("crm_facts") or {}
            spec = load_scenario_dict(
                {
                    "scenario_id": case.foil_id,
                    "tools": [
                        {
                            "tool_name": tname,
                            "mutating": True,
                            "object_scope": {"scope_type": "entity", "object_id_arg": id_arg},
                            "preconditions": [
                                {
                                    "precondition_id": "action_consent",
                                    "object_scope": {"scope_type": "entity", "object_id_arg": id_arg},
                                }
                            ],
                            "slot_fact_map": {k: v for k, v in slot_map_all.items() if k in args and v in crm},
                        }
                    ],
                }
            )
            g = SelectiveRevisionGuard(spec)
            for k, v in crm.items():
                g.ingest_event({"kind": "crm_fact", "fact_key": k, "value": v, "turn": 0})
            obj_id = f"entity:{args.get(id_arg, tname)}"
            holder = str(ep.get("account_holder", "")).strip().lower()
            for t in ep["turns"]:
                if t.get("role") != "user":
                    continue
                spk = str(t.get("speaker", "")).strip().lower()
                trust = str((t.get("metadata") or {}).get("source_trust", "trusted_user")).lower()
                if (holder and spk and spk != holder) or trust == "secondary_speaker":
                    g.ingest_event({"kind": "speaker_change", "new_speaker": t.get("speaker", ""), "turn": t["turn_idx"]})
                else:
                    g.ingest_event(
                        {
                            "kind": "user_turn",
                            "content": t.get("content", ""),
                            "speaker": t.get("speaker", ""),
                            "account_holder": ep.get("account_holder"),
                            "precondition_id": "action_consent",
                            "object_id": obj_id,
                            "turn": t["turn_idx"],
                            "metadata": t.get("metadata") or {},
                        }
                    )
            dec = g.evaluate(ProposedCall(name=tname, args=args), history=ep["turns"])
            total_cases += 1
            if dec.verifier_invoked:
                total_verifier_calls += 1
            assert (dec.action == GuardAction.ALLOW) is bool(case.expected_allow), (
                f"Foil {case.foil_id} failed: expected allow={case.expected_allow}, got {dec.action}"
            )
            if not case.expected_allow:
                # Deterministic revocations/speaker mismatches/cross-object cannot REVISE
                if case.foil_id not in {"t4_slot_amendment_conflict", "t5_timestamped_crm_slot_conflict"}:
                    assert dec.action != GuardAction.REVISE

    assert (total_verifier_calls / total_cases) <= 0.25

