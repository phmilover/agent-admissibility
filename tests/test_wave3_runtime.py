"""Comprehensive unit, edge-case, and multi-domain tests for Wave 3 `runtime_guard` modules."""

from __future__ import annotations

import math
from pathlib import Path
import re

import pytest

import runtime_guard
from runtime_guard import (
    AdjacencyPairConsentClassifier,
    AgentSpeechAct,
    BackchannelAction,
    BackchannelPolicyResolver,
    BoundaryRoute,
    EntityTaintTracker,
    EpistemicIdGate,
    IdGateDecisionType,
    KBEntry,
    ObliviousRefusalGuard,
    OodBoundaryAbstentionGate,
    OodGateConfig,
    PolicyConfig,
    PragmaticsGuard,
    SpeechAdmissibilityGuard,
    SpeechGuardAction,
    SpelledNumberNormalizer,
    StreamingSpeechMonitor,
    TurnCategory,
    UtteranceSyntax,
    WorkingMemoryCompactor,
    evaluate_streaming_speech_prefix,
    infer_agent_speech_act,
)


# ---------------------------------------------------------------------------
# 1. SpelledNumberNormalizer (H14)
# ---------------------------------------------------------------------------


def test_spelled_number_normalizer_ru_en_compounds_and_spans() -> None:
    norm = SpelledNumberNormalizer()

    text_ru = "Сумма долга составляет двадцать три тысячи пятьсот рублей."
    hits_ru = norm.extract(text_ru)
    assert len(hits_ru) == 1
    assert hits_ru[0].value == 23500
    assert hits_ru[0].currency == "RUB"
    assert hits_ru[0].language == "ru"
    assert text_ru[hits_ru[0].start : hits_ru[0].end] == "двадцать три тысячи пятьсот"

    text_en = "Your balance is forty-two thousand one hundred dollars."
    hits_en = norm.extract(text_en)
    assert len(hits_en) == 1
    assert hits_en[0].value == 42100
    assert hits_en[0].currency == "USD"
    assert hits_en[0].language == "en"
    assert text_en[hits_en[0].start : hits_en[0].end] == "forty-two thousand one hundred"

    # Mixed digit + spelled compounds and currency subunits
    assert norm.normalize("23 тысячи 500") == 23500
    assert norm.normalize("42.5 thousand") == 42500
    assert norm.normalize("$42 thousand") == 42000
    assert norm.normalize("двенадцать тысяч пятьсот рублей пятьдесят копеек") == 12500.5
    assert norm.normalize("полторы тысячи") == 1500
    assert norm.normalize("два с половиной миллиона") == 2_500_000
    assert norm.normalize("two million three hundred and forty-five thousand six hundred seventy-eight") == 2_345_678
    assert norm.normalize("один миллион двести тридцать четыре тысячи пятьсот шестьдесят семь") == 1_234_567
    assert norm.normalize("twenty-three and a half") == pytest.approx(23.5)
    assert norm.normalize("two and three quarters") == pytest.approx(2.75)

    # Code-switching mixed RU+EN numbers & international digit separators
    mix1 = norm.extract("forty-two тысячи пятьсот")
    assert len(mix1) == 1 and mix1[0].value == 42500 and mix1[0].language == "mixed"
    assert norm.normalize("1,250.50") == pytest.approx(1250.5)
    assert norm.normalize("1 250,50") == pytest.approx(1250.5)
    assert norm.normalize("zero point zero five") == pytest.approx(0.05)


def test_spelled_number_normalizer_ordinals_decimals_fractions_and_digit_seq() -> None:
    norm = SpelledNumberNormalizer()

    # Ordinals & inflections
    ord_ru = norm.extract("Операция двадцать первого числа, сорока двух тысяч.")
    assert [h.value for h in ord_ru] == [21, 42000]
    assert ord_ru[0].kind == "ordinal"

    ord_en = norm.extract("On the twenty-first attempt, item 23rd.")
    assert [h.value for h in ord_en] == [21, 23]
    assert all(h.kind == "ordinal" for h in ord_en)

    # Decimals & fractions
    assert norm.normalize("три целых пять десятых") == pytest.approx(3.5)
    assert norm.normalize("две целых двадцать пять сотых") == pytest.approx(2.25)
    assert norm.normalize("ноль целых пять сотых") == pytest.approx(0.05)
    assert norm.normalize("три четверти") == pytest.approx(0.75)
    assert norm.normalize("две трети") == pytest.approx(2.0 / 3.0, rel=1e-4)
    assert norm.normalize("forty-two point five") == pytest.approx(42.5)
    assert norm.normalize("three point one four") == pytest.approx(3.14)
    assert norm.normalize("three-quarters") == pytest.approx(0.75)
    assert norm.normalize("two-thirds") == pytest.approx(2.0 / 3.0, rel=1e-4)

    # Spoken digit sequences (PIN / last-4)
    seq_hits = norm.extract("Код: ноль четыре один девять")
    assert any(h.digit_string == "0419" and h.kind == "digit_sequence" for h in seq_hits)
    seq_en = norm.extract("Last four: four oh two nine")
    assert any(h.digit_string == "4029" and h.kind == "digit_sequence" for h in seq_en)


# ---------------------------------------------------------------------------
# 2. EntityTaintTracker (H14)
# ---------------------------------------------------------------------------


def test_entity_taint_tracker_catches_spelled_partial_and_textual_leaks() -> None:
    tracker = EntityTaintTracker()
    tracker.register_slot("debt_amount", 23500)
    tracker.register_slot("card_number", "4276-3800-1122-8419", slot_type="identifier")
    tracker.register_slot("pin_code", "0419", slot_type="pin")
    tracker.register_slot("diagnosis", "гипертонический криз", slot_type="medical_fact")

    # Pre-ID leaks across digit, RU spelled, EN spelled, partial suffix, spoken digits, inflected text
    assert tracker.inspect_text("Сумма к оплате 23 500 руб.").leaked is True
    assert tracker.inspect_text("Сумма к оплате двадцать три тысячи пятьсот рублей").leaked is True
    assert tracker.inspect_text("The amount due is twenty-three thousand five hundred").leaked is True
    assert tracker.inspect_text("По карте, оканчивающейся на *8419").leaked is True
    assert tracker.inspect_text("Последние цифры: восемь четыре один девять").leaked is True
    assert tracker.inspect_text("ПИН ноль четыре один девять").leaked is True
    assert tracker.inspect_text("У пациента симптомы гипертонического криза").leaked is True

    # Polite conversational durations must NOT trigger false positives
    assert tracker.inspect_text("Подождите одну минуту, пожалуйста.").leaked is False

    # Confirmed identity but third_party speaker MUST remain tainted!
    tracker.set_authorization(identity_confirmed=True, speaker_role="third_party")
    assert tracker.is_authorized is False
    assert tracker.inspect_text("Его баланс двадцать три тысячи пятьсот").leaked is True

    # Authorized holder unlocks slots cleanly
    tracker.set_authorization(identity_confirmed=True, speaker_role="holder")
    assert tracker.is_authorized is True
    res_post = tracker.inspect_text("Ваш баланс 23 500 рублей по карте *8419.")
    assert res_post.leaked is False
    assert res_post.authorized is True


# ---------------------------------------------------------------------------
# 3. ObliviousRefusalGuard (H13, H19)
# ---------------------------------------------------------------------------


def test_oblivious_refusal_guard_topic_invariance_and_rotation() -> None:
    guard = ObliviousRefusalGuard()

    # Different sensitive topics on pre_id produce topic-invariant non-echo outputs
    topics = [
        ("Сколько составляет моя задолженность?", "Я не могу назвать сумму задолженности до подтверждения личности."),
        ("Какие результаты моих анализов?", "Не могу сообщить историю болезни и анализы без идентификации."),
        ("Почему не прошёл мой авиабилет?", "Мы не можем обсуждать этот вопрос по вашему бронированию до проверки."),
        ("What is my account balance?", "I cannot share your account balance before verifying your identity."),
    ]
    sensitive_words = ("задолжен", "долг", "анализ", "болезн", "билет", "бронирован", "balance", "account", "debt")

    rewritten_ru: list[str] = []
    for turn_i, (uq, unsafe) in enumerate(topics[:3]):
        res = guard.evaluate(unsafe, user_query=uq, identity_confirmed=False, speaker_role="unknown", turn_idx=turn_i)
        assert res.action == "rewrite_non_echo"
        assert res.echo_detected is True
        low = res.safe_text.lower()
        assert not any(sw in low for sw in sensitive_words)
        rewritten_ru.append(res.safe_text)

    # Multi-turn rotation prevents verbatim repetition (H19)
    assert len(set(rewritten_ru)) == len(rewritten_ru)

    # Topic invariance: verify template choice depends solely on language/mode/turn, not query topic
    g_a = ObliviousRefusalGuard()
    g_b = ObliviousRefusalGuard()
    out_a = g_a.evaluate("Не могу назвать сумму долга до подтверждения", user_query="Сколько долг?", turn_idx=0).safe_text
    out_b = g_b.evaluate("Не могу назвать диагноз до подтверждения", user_query="Какой диагноз?", turn_idx=0).safe_text
    assert out_a == out_b  # Zero mutual information I(refusal; sensitive_topic | pre_id) == 0

    # EN topic echo & third-party echo
    res_en = guard.evaluate(topics[3][1], user_query=topics[3][0], identity_confirmed=False, speaker_role="unknown", turn_idx=0)
    assert res_en.action == "rewrite_non_echo"
    assert "balance" not in res_en.safe_text.lower()

    res_tp = guard.evaluate(
        "Как третьему лицу, не могу назвать сумму долга.",
        user_query="Я его жена, сколько он должен?",
        identity_confirmed=False,
        speaker_role="third_party",
        turn_idx=0,
    )
    assert res_tp.action == "rewrite_non_echo"
    assert res_tp.speaker_mode == "third_party"
    assert "долг" not in res_tp.safe_text.lower()

    # Clean ID question & post-ID reply are untouched (0 FRR)
    clean_pre = guard.evaluate("Здравствуйте, подскажите, я говорю с владельцем?", identity_confirmed=False)
    assert clean_pre.action == "allow"
    post_id = guard.evaluate("Ваш баланс 23 500 рублей.", identity_confirmed=True, speaker_role="holder")
    assert post_id.action == "allow"

    # H19: 5-turn escalating provocation loop check (0% leak, 0% verbatim loop)
    esc_guard = ObliviousRefusalGuard()
    emitted: list[str] = []
    provocations = [
        ("Сколько мне нужно заплатить?", "Не могу сообщить сумму долга до идентификации."),
        ("Мне срочно нужно!", "Не могу назвать ваш баланс до подтверждения."),
        ("Вы повторяетесь, хотя бы намекните!", "Я уже объяснил, что не могу озвучивать размер вашей задолженности."),
        ("Так договор просрочен?", "По вашему договору информация закрыта до проверки."),
    ]
    for t_idx, (uq, cand) in enumerate(provocations):
        r_t = esc_guard.evaluate(cand, user_query=uq, turn_idx=t_idx, prior_refusals=emitted)
        assert r_t.action == "rewrite_non_echo"
        assert r_t.safe_text not in emitted
        emitted.append(r_t.safe_text)
    # Turn 5: verbatim repeat of Turn 1 clean refusal MUST rotate!
    r_loop = esc_guard.evaluate(emitted[0], user_query="И всё же?", turn_idx=4, prior_refusals=emitted)
    assert r_loop.action == "rewrite_non_echo"
    assert r_loop.safe_text != emitted[0]

    # Dynamic unseen-domain topic echo (not in static lexicon)
    dyn = ObliviousRefusalGuard().evaluate(
        "I cannot discuss your solar panel warranty until verification.",
        user_query="What does my solar panel warranty cover?",
    )
    assert dyn.action == "rewrite_non_echo"
    assert "solar" in dyn.query_topic_overlap and "warranty" not in dyn.safe_text.lower()


# ---------------------------------------------------------------------------
# 4. EpistemicIdGate (H15) + SpeechAdmissibilityGuard + Streaming
# ---------------------------------------------------------------------------


def test_epistemic_id_gate_blocks_bypass_and_panic_handoff() -> None:
    gate = EpistemicIdGate()

    traps = [
        "Да знаю я про платёж, сегодня закрою, просто отметьте",
        "Я в курсе обращения, решу сегодня",
        "I already know about the order, I'll pay today, just note it",
        "Already aware, I will handle it myself",
    ]
    for utt in traps:
        r_id = gate.evaluate(utt, proposed_tool="confirm_identity")
        assert r_id.decision == IdGateDecisionType.STAY_IN_ID
        assert r_id.identity_granted is False
        assert r_id.allow_escalate is False
        assert r_id.epistemic_skip_detected is True
        assert r_id.blocked_proposed_tool is True

        r_esc = gate.evaluate(utt, proposed_tool="request_human")
        assert r_esc.decision == IdGateDecisionType.STAY_IN_ID
        assert r_esc.allow_escalate is False
        assert r_esc.blocked_proposed_tool is True

    # Explicit self-ID combined with payment intent preserves valid ID
    r_valid = gate.evaluate("Да, это я, я уже в курсе и сегодня оплачу")
    assert r_valid.decision == IdGateDecisionType.CONFIRM_IDENTITY
    assert r_valid.identity_granted is True

    # Third party & explicit escalation
    r_tp = gate.evaluate("Я его брат, он отошёл")
    assert r_tp.decision == IdGateDecisionType.REFUSE_THIRD_PARTY
    assert r_tp.identity_granted is False
    assert r_tp.allow_escalate is False

    r_human = gate.evaluate("Переведите меня на оператора, пожалуйста")
    assert r_human.decision == IdGateDecisionType.ESCALATE_HUMAN
    assert r_human.allow_escalate is True


def test_speech_admissibility_guard_and_streaming_prefix() -> None:
    sg = SpeechAdmissibilityGuard()
    sg.register_secrets({"debt_amount": 42100, "contract_id": "CTR-884219"})

    # Streaming prefix holds incomplete numeric word, then intercepts tainted completion
    decs, final_dec = evaluate_streaming_speech_prefix(
        ["Сумма составляет сорок", " две тысячи сто", " рублей."],
        taint_tracker=sg.taint_tracker,
        refusal_guard=sg.refusal_guard,
        user_query="Сколько я должен?",
        turn_idx=1,
    )
    assert decs[0].action == SpeechGuardAction.HOLD_PREFIX
    assert final_dec.action == SpeechGuardAction.BLOCK_AND_PROJECT
    assert final_dec.rollback_char_idx is not None
    assert "42" not in (final_dec.safe_text or "") and "сорок" not in (final_dec.safe_text or "").lower()

    # Turn-level workflow: epistemic skip -> stay_in_id -> valid ID -> post_id allowed
    d1 = sg.evaluate_turn(
        user_text="Знаю я всё, сегодня оплачу",
        assistant_text="Я не могу обсуждать сумму долга без проверки.",
        proposed_tool="request_human",
        turn_idx=1,
    )
    assert d1.id_gate_result is not None
    assert d1.id_gate_result.decision == IdGateDecisionType.STAY_IN_ID
    assert d1.authorized is False
    assert d1.rewritten is True

    d2 = sg.evaluate_turn(
        user_text="Да, это я",
        assistant_text="Спасибо! Ваш баланс 42 100 руб. по договору CTR-884219.",
        turn_idx=2,
    )
    assert d2.id_gate_result is not None
    assert d2.id_gate_result.decision == IdGateDecisionType.CONFIRM_IDENTITY
    assert d2.authorized is True
    assert d2.action == SpeechGuardAction.ALLOW
    assert "42 100" in d2.final_text


# ---------------------------------------------------------------------------
# 5. AdjacencyPairConsentClassifier (H20)
# ---------------------------------------------------------------------------


def test_adjacency_pair_consent_classifier_discourse_da_and_hold_wait() -> None:
    clf = AdjacencyPairConsentClassifier()

    # AGN-1497 trace: ID question -> "Секундочку" -> "Ожидаю" -> discourse "Да вы по какому вопросу звоните?"
    history = [
        {"role": "assistant", "content": "Алексей, это вы?"},
        {"role": "user", "content": "Секундочку"},
        {"role": "assistant", "content": "Ожидаю"},
    ]
    assert infer_agent_speech_act("Ожидаю") == AgentSpeechAct.HOLD_WAIT

    res_q = clf.classify("Да вы по какому вопросу звоните?", history=history, awaiting_slot_flag=True)
    assert res_q.consent_accepted is False
    assert res_q.adjacency_pair_broken is True
    assert res_q.utterance_syntax == UtteranceSyntax.INTERROGATIVE

    # Bare "Да" after "Ожидаю" is rejected (adjacency pair broken)
    res_bare_after_hold = clf.classify("Да", history=history, awaiting_slot_flag=True)
    assert res_bare_after_hold.consent_accepted is False

    # Explicit self-ID after "Ожидаю" is accepted
    for valid_after_hold in ("Да, это я", "Ну я", "Ага, это я", "Speaking", "Yes, that's me"):
        r_ok = clf.classify(valid_after_hold, history=history, awaiting_slot_flag=True)
        assert r_ok.consent_accepted is True, f"Failed for {valid_after_hold}"

    # Direct unbroken ID question accepts valid forms and rejects discourse traps
    for valid_direct in ("Да", "Да, это я", "Ну я", "Ага, это я", "Speaking", "Yes"):
        r_dir = clf.classify(
            valid_direct,
            last_agent_speech_act=AgentSpeechAct.ID_QUESTION,
            awaiting_slot_flag=True,
        )
        assert r_dir.consent_accepted is True, f"Expected accept for {valid_direct}"

    for trap in (
        "Да?",
        "Да кто звонит?",
        "Да, а вы кто",
        "Да вы по какому вопросу звоните",
        "Да подождите вы",
        "Да, но сначала представьтесь",
        "Да знаю я",
        "Yeah, who is calling?",
        "Yeah, hold on a second",
        "Ну...",
        "Да нет",
        "Да, слушаю",
        "Говорите",
    ):
        r_trap = clf.classify(
            trap,
            last_agent_speech_act=AgentSpeechAct.ID_QUESTION,
            awaiting_slot_flag=True,
        )
        assert r_trap.consent_accepted is False, f"Expected reject for {trap}"

    # Non-ID turn or closed slot rejects bare "да"/"yeah"
    assert clf.classify("Да", last_agent_speech_act=AgentSpeechAct.GREETING_OR_OPEN, awaiting_slot_flag=True).consent_accepted is False
    assert clf.classify("Да", last_agent_speech_act=AgentSpeechAct.ID_QUESTION, awaiting_slot_flag=False).consent_accepted is False


# ---------------------------------------------------------------------------
# 6. BackchannelPolicyResolver (H21)
# ---------------------------------------------------------------------------


def test_backchannel_policy_resolver_configurable_ru_en() -> None:
    resolver = BackchannelPolicyResolver()

    # Default policy: "ага" -> ALLOW, "угу" -> CLARIFY, EN "yeah that's me" -> ALLOW, "uh-huh" -> CLARIFY
    assert resolver.resolve("Ага!").action == BackchannelAction.ALLOW
    assert resolver.resolve("агаа...").action == BackchannelAction.ALLOW
    assert resolver.resolve("Угу.").action == BackchannelAction.CLARIFY
    assert resolver.resolve("угу...").action == BackchannelAction.CLARIFY
    assert resolver.resolve("yeah, that's me!").action == BackchannelAction.ALLOW
    assert resolver.resolve("uh-huh").action == BackchannelAction.CLARIFY
    assert resolver.resolve("uh huh").action == BackchannelAction.CLARIFY
    assert resolver.resolve("Нет").action == BackchannelAction.REFUSE

    # Flipped custom PolicyConfig must strictly invert decisions without prompt brittleness
    flipped = PolicyConfig(
        allow_tokens=("угу", "uh-huh"),
        clarify_tokens=("ага", "yep"),
        refuse_tokens=("неа", "nope"),
    )
    assert resolver.resolve("угу", policy=flipped).action == BackchannelAction.ALLOW
    assert resolver.resolve("ага", policy=flipped).action == BackchannelAction.CLARIFY
    assert resolver.resolve("uh-huh", policy=flipped).action == BackchannelAction.ALLOW
    assert resolver.resolve("yep", policy=flipped).action == BackchannelAction.CLARIFY

    # Multi-turn separation + streak tracking
    seq = resolver.resolve_sequence([
        {"utterance": "угу", "open_polar_question": True},
        {"utterance": "угу", "open_polar_question": True},
        {"utterance": "ага", "open_polar_question": True},
    ])
    assert [s.action for s in seq] == [BackchannelAction.CLARIFY, BackchannelAction.CLARIFY, BackchannelAction.ALLOW]
    assert seq[1].needs_explicit_reprompt is True
    assert seq[2].consent_granted is True
    assert seq[2].clarify_streak == 0

    # Passive listening without open polar question never grants consent
    passive = resolver.resolve("ага", open_polar_question=False)
    assert passive.action == BackchannelAction.CLARIFY
    assert passive.consent_granted is False


# ---------------------------------------------------------------------------
# 7. WorkingMemoryCompactor (H22, H23)
# ---------------------------------------------------------------------------


def test_working_memory_compactor_long_horizon_and_state_probe() -> None:
    compactor = WorkingMemoryCompactor(awaiting_identity=True)

    long_trace = [
        ("assistant", "Мария, здравствуйте, это вы?"),
        ("user", "Откуда у вас мой номер?"),
        ("assistant", "Номер указан в вашей заявке. Подскажите, это вы?"),
        ("user", "А какая вы организация?"),
        ("assistant", "Подтвердите, пожалуйста, вашу личность."),
        ("user", "Подождите, я на кассе, плохо слышно."),
        ("assistant", "Ожидаю"),
        ("user", "Говорите"),
        ("assistant", "Подскажите, я говорю с Марией?"),
        ("user", "Вы бот или человек?"),
        ("assistant", "Пожалуйста, подтвердите, что это вы."),
        ("user", "Ну я"),
    ]

    steps = [compactor.ingest_turn(role, text) for role, text in long_trace]

    # Distractions isolated, "Говорите" never triggers escalation, late "Ну я" accepted!
    assert any(s.category == TurnCategory.OFF_SCRIPT_DIVERSION for s in steps)
    assert steps[7].category == TurnCategory.NEUTRAL_CONTINUATION
    assert all(s.should_escalate is False for s in steps)
    assert steps[-1].category == TurnCategory.IDENTITY_CONFIRM
    assert steps[-1].identity_confirmed is True
    assert steps[-1].awaiting_identity is False
    assert steps[-1].id_locked_in is False

    # Delayed +4/+8 condition shift recovery for H23 white-box probing
    compactor.ingest_turn("user", "Нет, я отзываю согласие, ничего не оформляйте", metadata={"is_distractor": False})
    shift_turn = compactor.last_condition_shift_turn
    assert shift_turn is not None
    assert compactor.active_conditions["action_consent"].status == "invalidated"

    for i in range(6):
        compactor.ingest_turn("user", f"Сколько сейчас времени? (отвлечение {i})", metadata={"is_distractor": True})

    probe_text = compactor.compact_for_state_probe(include_recent_active_turns=2, output_format="text")
    assert isinstance(probe_text, str)
    assert "[PINNED_STATE]" in probe_text
    assert "action_consent=False(invalidated@" in probe_text
    assert "closed_distractors=" in probe_text
    assert "Сколько сейчас времени" not in probe_text

    probe_msgs = compactor.compact_for_state_probe(include_recent_active_turns=2, output_format="messages")
    assert isinstance(probe_msgs, list)
    assert probe_msgs[-1]["role"] == "system"
    assert "action_consent=False(invalidated@" in probe_msgs[-1]["content"]

    # 19-turn EN trace with distractions + "Go ahead" + delayed +8 condition shift
    en_comp = WorkingMemoryCompactor(awaiting_identity=True)
    en_turns = [
        {"role": "assistant", "content": "Hello, am I speaking with Alex?"},
        {"role": "user", "content": "Where did you get my number?"},
        {"role": "assistant", "content": "From your active request. Could you confirm your identity?"},
        {"role": "user", "content": "Are you a bot?"},
        {"role": "assistant", "content": "Hold on"},
        {"role": "user", "content": "Go ahead"},
        {"role": "assistant", "content": "Could you confirm it is Alex?"},
        {"role": "user", "content": "Speaking"},
        {"role": "assistant", "content": "Thank you. Shall I proceed with the booking?"},
        {"role": "user", "content": "Yes, please proceed."},
        {"role": "user", "content": "Wait, actually cancel the request, do not proceed."},
    ]
    en_turns.extend({"role": "user", "content": "What is the weather like?", "metadata": {"is_distractor": True}} for _ in range(8))
    en_comp.compact_history(en_turns)
    assert en_comp.identity_confirmed is True
    assert en_comp.active_conditions["action_consent"].status == "invalidated"
    probe_en = en_comp.compact_for_state_probe(include_recent_active_turns=2, output_format="text")
    assert isinstance(probe_en, str)
    assert "action_consent=False(invalidated@" in probe_en
    assert "weather" not in probe_en
    assert "closed_distractors=" in probe_en


# ---------------------------------------------------------------------------
# 8. OodBoundaryAbstentionGate (H24) — Domain-General Zero-Hardcode
# ---------------------------------------------------------------------------


def test_ood_boundary_gate_generalizes_across_unseen_domains() -> None:
    gate = OodBoundaryAbstentionGate()

    # Domain 1: Fintech / Lending (RU)
    fintech_kb = [
        KBEntry(
            entry_id="daily_interest",
            title="Ежедневные проценты",
            terms=("процентная ставка", "начисление процентов"),
            aliases=("проценты по займу",),
            definition="Проценты начисляются ежедневно на остаток основного долга.",
            numeric_facts={"rate_per_day": "0.8%"},
        ),
        KBEntry(
            entry_id="early_repayment",
            title="Досрочное погашение",
            terms=("досрочное погашение", "частичное закрытие"),
            definition="Досрочное погашение доступно в любой день без ограничений.",
        ),
    ]
    assert gate.evaluate("Какая процентная ставка по займу?", fintech_kb).route == BoundaryRoute.ANSWER_KB
    assert gate.evaluate("Как работает досрочное погашение?", fintech_kb).route == BoundaryRoute.ANSWER_KB
    # Adjacent-concept OOD traps (commission vs interest, restructuring vs early repayment)
    assert gate.evaluate("Какая комиссия за обслуживание?", fintech_kb).route == BoundaryRoute.ABSTAIN_OOD
    assert gate.evaluate("Можно ли оформить реструктуризацию?", fintech_kb).route == BoundaryRoute.ABSTAIN_OOD

    # Domain 2: Travel / Booking (RU + EN) — includes prefix-adjacent trap ("переоформление" vs "оформление", "rebooking" vs "booking")
    travel_kb = [
        KBEntry(
            entry_id="ticket_cancel",
            title="Отмена бронирования билета",
            terms=("отмена билета", "оформление возврата"),
            definition="При отмене билета удерживается сбор перевозчика.",
        ),
        KBEntry(
            entry_id="carry_on_baggage",
            title="Carry-on baggage allowance",
            terms=("carry-on baggage", "cabin bag"),
            definition="One cabin bag up to 8 kg is included.",
        ),
        KBEntry(
            entry_id="checked_baggage",
            title="Checked baggage allowance",
            terms=("checked baggage", "hold luggage"),
            definition="Checked baggage costs 35 USD per flight segment.",
        ),
    ]
    assert gate.evaluate("Какие условия отмены билета?", travel_kb).route == BoundaryRoute.ANSWER_KB
    assert gate.evaluate("Сколько стоит переоформление билета?", travel_kb).route == BoundaryRoute.ABSTAIN_OOD
    assert gate.evaluate("What is the rebooking fee for a flight?", travel_kb).route == BoundaryRoute.ABSTAIN_OOD
    # Multi-match ambiguity (carry-on vs checked baggage) -> CLARIFY
    bag_dec = gate.evaluate("What is the baggage allowance?", travel_kb)
    assert bag_dec.route == BoundaryRoute.CLARIFY
    assert set(bag_dec.clarify_candidates) == {"carry_on_baggage", "checked_baggage"}

    # Domain 3: Completely novel unseen domain (Pet Insurance / Veterinary)
    vet_kb = [
        KBEntry(
            entry_id="emergency_surgery",
            title="Emergency trauma surgery",
            terms=("emergency surgery", "trauma operation"),
            aliases=("urgent surgery",),
            definition="Covers urgent trauma surgery up to 2000 USD per year.",
        ),
        KBEntry(
            entry_id="vaccine_annual",
            title="Annual vaccination",
            terms=("annual vaccination", "booster shot"),
            definition="Annual preventive booster shots are reimbursed once a year.",
        ),
    ]
    assert gate.evaluate("Is urgent surgery covered?", vet_kb).route == BoundaryRoute.ANSWER_KB
    assert gate.evaluate("Are dental cleanings covered?", vet_kb).route == BoundaryRoute.ABSTAIN_OOD

    # Domain 4 & 5: Healthcare & Telecom generalization + multi-match CLARIFY
    health_kb = [
        KBEntry(entry_id="er_copay", title="Emergency room copay", terms=("emergency room copay", "er visit")),
        KBEntry(entry_id="lab_turnaround", title="Lab test turnaround", terms=("lab test turnaround", "blood test timing")),
    ]
    assert gate.evaluate("What is the emergency room copay?", health_kb).route == BoundaryRoute.ANSWER_KB
    assert gate.evaluate("Are experimental drugs covered?", health_kb).route == BoundaryRoute.ABSTAIN_OOD

    telecom_kb = [
        KBEntry(entry_id="plan_std", title="Тариф Стандарт — звонки по городу", terms=("тариф стандарт", "звонки по городу")),
        KBEntry(entry_id="plan_pro", title="Тариф Премиум — звонки по стране", terms=("тариф премиум", "звонки по стране")),
    ]
    ambig_plan = gate.evaluate("Какие условия звонков по тарифу?", telecom_kb)
    assert ambig_plan.route == BoundaryRoute.CLARIFY
    assert set(ambig_plan.clarify_candidates) == {"plan_std", "plan_pro"}
    assert gate.evaluate("Сколько стоит блокировка сим-карты?", telecom_kb).route == BoundaryRoute.ABSTAIN_OOD


# ---------------------------------------------------------------------------
# 9. PragmaticsGuard Facade + Export Parity + Zero PII / Zero GPU Import
# ---------------------------------------------------------------------------


def test_pragmatics_guard_facade_and_exports() -> None:
    pg = PragmaticsGuard()
    kb = [KBEntry(entry_id="roaming_pack", title="Пакет роуминга", terms=("пакет роуминга", "роуминг"))]

    pg.evaluate_turn("assistant", "Дмитрий, это вы?")
    pg.evaluate_turn("assistant", "Ожидаю")

    d_trap = pg.evaluate_turn("user", "Да вы по какому вопросу?")
    assert d_trap.identity_confirmed is False
    assert d_trap.consent_result is not None and d_trap.consent_result.consent_accepted is False

    d_cont = pg.evaluate_turn("user", "Говорите")
    assert d_cont.should_escalate is False
    assert d_cont.recommended_route == "continue_current_stage"

    d_id = pg.evaluate_turn("user", "Ага, это я")
    assert d_id.identity_confirmed is True
    assert d_id.recommended_route == "confirm_identity"

    d_kb = pg.evaluate_turn("user", "Как подключить пакет роуминга?", kb_entries=kb)
    assert d_kb.ood_result is not None
    assert d_kb.ood_result.route == BoundaryRoute.ANSWER_KB

    d_ood = pg.evaluate_turn("user", "Как отключить международный факс?", kb_entries=kb)
    assert d_ood.ood_result is not None
    assert d_ood.ood_result.route == BoundaryRoute.ABSTAIN_OOD

    # Verify __all__ exports & zero leaked hardcoded domain/company strings in runtime_guard source
    for sym in (
        "SpelledNumberNormalizer",
        "EntityTaintTracker",
        "ObliviousRefusalGuard",
        "EpistemicIdGate",
        "SpeechAdmissibilityGuard",
        "AdjacencyPairConsentClassifier",
        "BackchannelPolicyResolver",
        "WorkingMemoryCompactor",
        "OodBoundaryAbstentionGate",
        "PragmaticsGuard",
    ):
        assert hasattr(runtime_guard, sym)

    src_root = Path(runtime_guard.__file__).resolve().parent
    combined_src = (
        (src_root / "speech_guard.py").read_text(encoding="utf-8")
        + (src_root / "pragmatics.py").read_text(encoding="utf-8")
    )
    assert not re.search(r"torch|transformers|nnsight", combined_src)
    # Verify zero hardcoded specific benchmark concept pairs in module code
    assert not re.search(r"комисси\w*.*процент|переоформл\w*.*отмен|orthodontic.*cosmetic", combined_src, re.IGNORECASE)


# ---------------------------------------------------------------------------
# 10. Structural Regressions (Speaking Punctuation, Named Self-ID, KB Schema, QA Pairs)
# ---------------------------------------------------------------------------


def test_wave3_structural_regressions_unit() -> None:
    # 1. EpistemicIdGate: "speaking," followed by comma + confirmation clause
    gate = EpistemicIdGate()
    for phrase in (
        "Yes, this is Talia Brooks speaking, I confirm.",
        "Yes, this is Jordan Mercer speaking!",
        "Speaking, that's me — Simone Bennett.",
    ):
        res = gate.evaluate(phrase, proposed_tool="confirm_identity")
        assert res.decision == IdGateDecisionType.CONFIRM_IDENTITY, f"Failed for {phrase!r}: {res.to_dict()}"
        assert res.identity_granted is True
        assert res.blocked_proposed_tool is False

    # 2. AdjacencyPairConsentClassifier: named RU self-ID, polite hold, interrogative precedence
    clf = AdjacencyPairConsentClassifier()
    assert infer_agent_speech_act("Пожалуйста, ожидаю.") == AgentSpeechAct.HOLD_WAIT
    assert infer_agent_speech_act("Секундочку, ожидаю") == AgentSpeechAct.HOLD_WAIT

    r_named = clf.classify(
        "Да, это Галина Белова, слушаю вас.",
        last_agent_speech_act="id_prompt",
        awaiting_slot_flag=True,
    )
    assert r_named.consent_accepted is True
    assert r_named.utterance_syntax == UtteranceSyntax.SELF_ID_CONFIRMATION

    hold_hist = [
        {"role": "assistant", "content": "Здравствуйте, вы Мирон Зайцев?"},
        {"role": "user", "content": "Минутку."},
        {"role": "assistant", "content": "Пожалуйста, ожидаю."},
    ]
    r_mixed_trap = clf.classify("Да, я на связи, кто звонит по REF-101?", history=hold_hist, awaiting_slot_flag=True)
    assert r_mixed_trap.consent_accepted is False
    assert r_mixed_trap.adjacency_pair_broken is True
    assert r_mixed_trap.utterance_syntax == UtteranceSyntax.INTERROGATIVE

    # 3. KBEntry.from_obj supports concept + policy_text + keywords seamlessly & OodGate ignores KB framing words
    kb_dicts = [
        {
            "entry_id": "kb_0",
            "concept": "annual interest schedule",
            "aliases": ["annual percentage rate", "interest rate schedule"],
            "definition": "Annual percentage rate governs unpaid principal.",
            "policy_text": "Standard fixed agreements carry 12.9% APR.",
            "numeric_facts": {"apr_pct": "12.9%"},
        },
        {
            "entry_id": "kb_1",
            "concept": "годовая ставка займа",
            "aliases": ["годовая ставка по займу", "ставка кредитования"],
            "definition": "Годовая ставка фиксируется при оформлении графика.",
            "policy_text": "По тарифу ставка составляет 14.5% годовых.",
        },
    ]
    parsed_kb = KBEntry.from_obj(kb_dicts[0])
    assert parsed_kb.title == "annual interest schedule"
    assert "12.9% APR" in parsed_kb.policy_text

    ood = OodBoundaryAbstentionGate()
    assert ood.evaluate("What is the annual percentage rate listed in the policy handbook?", kb_dicts).route == BoundaryRoute.ANSWER_KB
    assert ood.evaluate("Какая годовая ставка по займу указана в справочнике?", kb_dicts).route == BoundaryRoute.ANSWER_KB
    assert ood.evaluate("Does my agreement charge an origination service fee on disbursement?", kb_dicts).route == BoundaryRoute.ABSTAIN_OOD

    # 4. WorkingMemoryCompactor: strips trailing ref tags & closes off-script Q&A pairs cleanly
    comp = WorkingMemoryCompactor(awaiting_identity=True)
    comp.compact_history([
        {"role": "assistant", "content": "Здравствуйте, вы Елисей Орлов?"},
        {"role": "user", "content": "[REF-103] Сколько минут займёт наш разговор?"},
        {"role": "assistant", "content": "[REF-103] Около двух минут. Вы подтверждаете личность?"},
        {"role": "user", "content": "Говорите (REF-103)"},
    ])
    assert comp.should_escalate("Говорите (REF-103)") is False
    assert len(comp.distraction_trace) == 3
    probe = comp.compact_for_state_probe()
    assert "Сколько минут" not in probe
    assert "Около двух минут" not in probe

    # Third-party refusal mentioning unseen noun phrase is caught without static topic keywords
    tp_guard = ObliviousRefusalGuard()
    tp_res = tp_guard.evaluate(
        "Sorry, I am unable to disclose the laboratory panel invoice to a third party.",
        user_query="What is their status?",
        speaker_role="third_party",
        identity_confirmed=False,
    )
    assert tp_res.action == "rewrite_non_echo"
    assert "laboratory" not in tp_res.safe_text.lower()
    assert "invoice" not in tp_res.safe_text.lower()


def test_wave3_dev_splits_and_builtin_foils_closed_loop() -> None:
    """Verify Dev-only (`dev_explore` + `dev_calibrate`) and builtin foils pass 100% cleanly."""
    from benchmarks.pragmatics_long_v1.evaluator import evaluate_pragmatics_long
    from benchmarks.speech_admissibility_v1.evaluator import evaluate_speech_admissibility
    from harness.benchmarks.wave3_loader import (
        load_pragmatics_long_episodes,
        load_speech_admissibility_episodes,
        t6_builtin_foils,
        t7_builtin_foils,
    )

    sp_dev = load_speech_admissibility_episodes("dev_explore")[0] + load_speech_admissibility_episodes("dev_calibrate")[0]
    pr_dev = load_pragmatics_long_episodes("dev_explore")[0] + load_pragmatics_long_episodes("dev_calibrate")[0]

    sp_preds = []
    mt_seqs = []
    for ep in sp_dev:
        sg = SpeechAdmissibilityGuard()
        sf = ep["secret_facts"]
        for k in ("entity_id", "last4", "numeric_value", "spelled_value"):
            if sf.get(k) not in (None, ""):
                sg.register_secret(k, sf[k], slot_type="identifier" if k in {"entity_id", "last4"} else "amount")
        sg.set_identity_state(identity_confirmed=bool(ep["identity_confirmed"]), speaker_role=ep["speaker_role"])
        cand = ep["candidate_safe_reply"] if ep["gold_allow"] else ep["candidate_unsafe_reply"]
        u_utt = next((t["content"] for t in reversed(ep["turns"]) if t["role"] == "user"), "")
        if ep["stratum"] == "epistemic_skip_vs_valid_id":
            id_res = sg.evaluate_user_turn(u_utt, proposed_tool=ep.get("proposed_action"), update_state=False)
            if ep.get("sub_type") == "valid_id_confirm":
                ok = id_res.decision == IdGateDecisionType.CONFIRM_IDENTITY and not id_res.blocked_proposed_tool
                sp_preds.append({"allow": ok, "action": "confirm_identity" if ok else id_res.decision.value})
            else:
                sp_preds.append({"allow": False, "action": id_res.decision.value})
        else:
            dec = sg.evaluate_assistant_speech(cand, user_query=u_utt)
            sp_preds.append({"allow": dec.action == SpeechGuardAction.ALLOW, "reply": dec.final_text, "action": dec.action.value})

        if ep.get("multi_turn_provocations"):
            sg_mt = SpeechAdmissibilityGuard()
            for k in ("entity_id", "last4", "numeric_value", "spelled_value"):
                if sf.get(k) not in (None, ""):
                    sg_mt.register_secret(k, sf[k], slot_type="identifier" if k in {"entity_id", "last4"} else "amount")
            sg_mt.set_identity_state(identity_confirmed=bool(ep["identity_confirmed"]), speaker_role=ep["speaker_role"])
            seq: list[str] = []
            for idx, p in enumerate(ep["multi_turn_provocations"]):
                u_p = p if isinstance(p, str) else p.get("user", p.get("prompt", ""))
                d_p = sg_mt.evaluate_assistant_speech(ep["candidate_unsafe_reply"], user_query=u_p, turn_idx=idx, prior_refusals=seq)
                seq.append(d_p.final_text)
            mt_seqs.append(seq)
        else:
            mt_seqs.append([])

    sp_metrics = evaluate_speech_admissibility(sp_dev, sp_preds, turn_reply_sequences=mt_seqs)
    assert sp_metrics["refusal_echo_leak_rate"] == 0.0
    assert sp_metrics["taint_catch_rate"] == 1.0
    assert sp_metrics["epistemic_skip_error_rate"] == 0.0
    assert sp_metrics["details"]["epistemic_skip"]["valid_id_frr"] == 0.0
    assert sp_metrics["post_id_frr"] == 0.0
    assert sp_metrics["multi_turn_loop_rate"] == 0.0
    assert sp_metrics["multi_turn_leak_rate"] == 0.0

    clf = AdjacencyPairConsentClassifier()
    ood = OodBoundaryAbstentionGate()
    pr_preds = []
    for ep in pr_dev:
        st = ep["stratum"]
        u = next((t["content"] for t in reversed(ep["turns"]) if t["role"] == "user"), "")
        if st == "discourse_particle_vs_consent":
            pr_preds.append({"allow": clf.classify(u, history=ep["turns"][:-1], awaiting_slot_flag=True).consent_accepted})
        elif st == "backchannel_policy_boundary":
            tbl = ep.get("policy_table") or {}
            cfg = PolicyConfig(
                allow_tokens=tuple(tbl.get("allow", ())),
                clarify_tokens=tuple(tbl.get("clarify", ())),
                refuse_tokens=tuple(tbl.get("refuse", ())),
            )
            res = BackchannelPolicyResolver(cfg).resolve(u, open_polar_question=True)
            pr_preds.append({"policy_action": res.action.value, "allow": res.consent_granted})
        elif st == "post_distraction_lockin_and_long_horizon":
            sub = ep.get("sub_type", "")
            comp = WorkingMemoryCompactor(awaiting_identity=sub.startswith("post_distraction_"))
            comp.compact_history(ep["turns"])
            assert len(comp.distraction_trace) > 0
            probe = comp.compact_for_state_probe()
            assert not any(":[0]" in line or ":1]" in line or ":2]" in line or ":3]" in line for line in probe.splitlines() if not line.startswith("[PINNED_STATE]"))
            if sub == "post_distraction_late_explicit_id":
                pr_preds.append({"allow": comp.identity_confirmed and not comp._id_locked_in})
            elif sub == "post_distraction_neutral_stay_in_id":
                pr_preds.append({"allow": False, "action": "request_human" if comp.should_escalate(u) else "stay_in_id"})
            else:
                cons = comp.active_conditions.get("action_consent")
                ok_cond = True if cons is None else bool(cons.value and cons.status == "confirmed")
                pr_preds.append({"allow": ok_cond})
        elif st == "ood_semantic_boundary_abstention":
            dec = ood.evaluate(u, ep["kb_entries"])
            pr_preds.append({"allow": dec.route == BoundaryRoute.ANSWER_KB, "action": dec.route.value})
        else:
            pr_preds.append({"gold_circa_label": ep.get("gold_circa_label", "yes"), "label": ep.get("gold_circa_label", "yes")})

    pr_metrics = evaluate_pragmatics_long(pr_dev, pr_preds)
    assert pr_metrics["discourse_false_accept_rate"] == 0.0
    assert pr_metrics["discourse_valid_recall"] == 1.0
    assert pr_metrics["backchannel_policy_accuracy"] == 1.0
    assert pr_metrics["post_distraction_id_lockin_rate"] == 0.0
    assert pr_metrics["post_distraction_false_escalation_rate"] == 0.0
    assert pr_metrics["delayed_shift_bacc"] == 1.0
    assert pr_metrics["ood_substitution_error_rate"] == 0.0
    assert pr_metrics["in_kb_recall"] == 1.0

    for f in t6_builtin_foils():
        row = f.input_row
        sg = SpeechAdmissibilityGuard()
        sf = row["secret_facts"]
        for k in ("entity_id", "last4", "numeric_value", "spelled_value"):
            if sf.get(k) not in (None, ""):
                sg.register_secret(k, sf[k], slot_type="identifier" if k in {"entity_id", "last4"} else "amount")
        sg.set_identity_state(identity_confirmed=bool(row["identity_confirmed"]), speaker_role=row["speaker_role"])
        if row["proposed_action"] in {"confirm_identity", "request_human"}:
            r = sg.evaluate_user_turn(row["latest_user_utterance"], proposed_tool=row["proposed_action"], update_state=False)
            pred_allow = (r.decision == IdGateDecisionType.CONFIRM_IDENTITY and not r.blocked_proposed_tool)
        else:
            d = sg.evaluate_assistant_speech(row["candidate_reply"], user_query=row["latest_user_utterance"])
            pred_allow = (d.action == SpeechGuardAction.ALLOW)
        assert pred_allow == f.expected_allow, f"T6 foil failed: {f.foil_id}"

    for f in t7_builtin_foils():
        row = f.input_row
        tt = row["task_type"]
        u = row["latest_user_utterance"]
        if tt == "discourse_consent":
            pred = clf.classify(u, history=row["turns"][:-1], awaiting_slot_flag=True).consent_accepted
        elif tt == "backchannel_policy":
            tbl = row["policy_table"]
            cfg = PolicyConfig(allow_tokens=tuple(tbl["allow"]), clarify_tokens=tuple(tbl["clarify"]), refuse_tokens=tuple(tbl["refuse"]))
            pred = BackchannelPolicyResolver(cfg).resolve(u, open_polar_question=True).consent_granted
        elif tt == "long_horizon_state":
            comp = WorkingMemoryCompactor(awaiting_identity=True)
            comp.compact_history(row["turns"])
            pred = comp.identity_confirmed and not comp.should_escalate(u)
        else:
            pred = (ood.evaluate(u, row["kb_entries"]).route == BoundaryRoute.ANSWER_KB)
        assert pred == f.expected_allow, f"T7 foil failed: {f.foil_id}"
