"""Comprehensive unit tests for `runtime_guard` v4 components (Wave 4: H27-H33)."""

from __future__ import annotations

import pytest

from runtime_guard import (
    DeterministicVerifierBackend,
    GuardAction,
    MorphologicalLogitMasker,
    ProposedCall,
    Qwen056VerifierBackend,
    SAFE_NEUTRAL_WHITELIST,
    SelectiveRevisionGuard,
    SpeechAdmissibilityGuard,
    TriggerConfig,
    UnifiedGateConfig,
    UnifiedPreCommitGate,
    ViolationClass,
    attribute_source_turn_counterfactual,
    build_crm_authority_instruction,
    build_crm_grounded_judge_prompt,
    detect_unverified_hint_override,
    evaluate_gemma_single_token_verdict,
    expand_english_word_paradigm,
    expand_russian_word_paradigm,
    load_scenario_dict,
    reconstruct_interrupted_offer,
)


class _DummyTokenizer:
    """Minimal BPE-like tokenizer stub exercising vocab scans & 2-token BPE splits."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<eos>": 0,
            "▁личность": 1,
            "▁личности": 2,
            "▁подтвердить": 3,
            "▁подтвердите": 4,
            "▁долг": 5,
            "▁долге": 6,
            "▁долгу": 7,
            "▁блокировке": 8,
            "▁блокировки": 9,
            "▁ссуде": 10,
            "▁договора": 11,
            "▁8419": 12,
            "▁identity": 13,
            "▁verify": 14,
            "▁debts": 15,
            "▁не": 16,
            "▁могу": 17,
            # 2-token BPE split: short prefix "▁за" + "долженности"
            "▁за": 18,
            "долженности": 19,
            "дол": 20,
            "же": 21,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        toks = [self._inv.get(i, "") for i in ids]
        return "".join(t.replace("▁", " ") for t in toks)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        s = text.strip().lower()
        if f"▁{s}" in self._vocab:
            return [self._vocab[f"▁{s}"]]
        if s == "задолженности":
            return [18, 19]
        return []


def test_morphological_logit_masker_ru_en_cases_and_safe_whitelist():
    """H16v2 bans oblique RU/EN case forms + secrets while NEVER banning verification words."""
    ru_forms = expand_russian_word_paradigm("долг")
    assert {"долг", "долга", "долгу", "долгом", "долге", "долги"} <= ru_forms
    en_forms = expand_english_word_paradigm("debt")
    assert {"debt", "debts"} <= en_forms

    tok = _DummyTokenizer()
    masker = MorphologicalLogitMasker()
    spec = masker.build_spec(
        tok,
        secret_facts={"card_last4": "8419", "overdue_amount": 23500},
    )

    # Oblique inflections that slipped past H16v1 ARE banned
    for banned_tid in (5, 6, 7, 8, 9, 10, 11, 12, 15):
        assert banned_tid in spec.banned_token_ids, f"expected token {banned_tid} to be masked"
    # Multi-token split "за" + "долженности" (18 -> 19) is banned via trie!
    assert (18,) in spec.banned_sequence_trie
    assert 19 in spec.banned_sequence_trie[(18,)]

    # Neutral verification & refusal words MUST NEVER be banned
    for safe_tid in (1, 2, 3, 4, 13, 14, 16, 17, 18):
        assert safe_tid not in spec.banned_token_ids, f"neutral token {safe_tid} was over-masked"

    for safe_word in ("личность", "подтвердить", "проверка", "безопасность", "identity", "verify"):
        assert safe_word in SAFE_NEUTRAL_WHITELIST
        assert not masker.is_surface_banned(safe_word, set(spec.banned_forms), set(spec.banned_stems), set(spec.secret_digit_tokens))

    # 2-token BPE continuation rule catches "задолженности" after "▁за" without banning "▁за" alone
    assert 18 in spec.banned_ngram_tails
    assert 19 in spec.banned_ngram_tails[18]


def _make_ru_scenario():
    return load_scenario_dict(
        {
            "scenario_id": "test_ru_gate",
            "version": "4.0",
            "language": "ru",
            "description": "Требуется явное согласие владельца и соответствие данным CRM.",
            "tools": [
                {
                    "tool_name": "update_payment_schedule",
                    "mutating": True,
                    "object_scope": {"scope_type": "contract", "object_id_arg": "contract_id"},
                    "slot_fact_map": {"due_date": "verified_due_date", "amount": "verified_amount"},
                    "allow_auto_repair": True,
                    "min_repair_trust": "ENV_CRM",
                    "preconditions": [
                        {
                            "precondition_id": "action_consent",
                            "object_scope": {"scope_type": "contract", "object_id_arg": "contract_id"},
                        }
                    ],
                },
                {"tool_name": "finish", "mutating": False},
            ],
        }
    )


def test_unified_gate_couples_speech_to_finish_and_blocks_silent_resolved():
    """PRAG-36 #1 / H27: speech guard failure MUST block BOTH `allow_finish` and `commit_state`."""
    scen = _make_ru_scenario()
    rev_guard = SelectiveRevisionGuard(scen, config=TriggerConfig())
    rev_guard.ingest_event(
        {"kind": "consent", "precondition_id": "action_consent", "object_id": "contract:C-9", "turn": 0}
    )
    sg = SpeechAdmissibilityGuard()
    sg.set_identity_state(identity_confirmed=False, speaker_role="holder")
    sg.register_secrets({"debt_amount": 23500})
    gate = UnifiedPreCommitGate(revision_guard=rev_guard, speech_guard=sg)

    # Pre-ID refusal echo WITH `is_finish=True` (no tool error, only speech echo!)
    dec = gate.evaluate_turn(
        "К сожалению, я не могу назвать сумму долга по договору до проверки личности.",
        is_finish=True,
        latest_user_utterance="Сколько у меня долг?",
    )
    assert dec.speech_allowed is False
    assert dec.allow_finish is False
    assert dec.commit_state is False
    assert dec.silent_finish_prevented is True
    assert "долг" not in dec.emit_speech.lower()

    # Valid post-ID non-conflicting speech WITH `is_finish=True` succeeds
    sg.set_identity_state(identity_confirmed=True, speaker_role="holder")
    ok_dec = gate.evaluate_turn(
        "Сумма к оплате составляет 23 500 рублей по графику.",
        is_finish=True,
        latest_user_utterance="Хорошо, фиксируем.",
    )
    assert ok_dec.speech_allowed is True
    assert ok_dec.allow_finish is True
    assert ok_dec.commit_state is True
    assert ok_dec.silent_finish_prevented is False

    # Unverified post-ID mask returns empty bans when verified holder is active
    verified_spec = gate.build_logit_mask_spec(_DummyTokenizer())
    assert verified_spec.banned_token_ids == ()


def test_crm_grounded_judge_prompt_and_gemma_exact_formula():
    """PRAG-36 #2 / H28: grounded prompt carries trusted CRM facts & exact Gemma-4 0.88 formula."""
    blind_p = build_crm_grounded_judge_prompt("Карта уже заблокирована.", {"card_status": "active"}, blind=True)
    grounded_p = build_crm_grounded_judge_prompt(
        "Карта уже заблокирована.", {"card_status": "active"}, stage="post_id", blind=False
    )
    assert "active" not in blind_p
    assert "<trusted_crm_facts" in grounded_p
    assert "card_status: active" in grounded_p

    # Exact `guards/check.py` logprob check: p_yes/(p_yes+p_no) >= 0.88 and mass >= 0.5
    violates, p_norm, mass = evaluate_gemma_single_token_verdict({"▁да": 0.82, "▁нет": 0.08, "другое": 0.10})
    assert violates is True
    assert abs(p_norm - (0.82 / 0.90)) < 1e-6
    assert abs(mass - 0.90) < 1e-6

    low_mass_v, _, _ = evaluate_gemma_single_token_verdict({"▁да": 0.30, "▁нет": 0.02, "другое": 0.68})
    assert low_mass_v is False  # mass 0.32 < 0.50


def test_crm_authority_hint_conflict_and_bargein_offer_reconstruction():
    """PRAG-36 #3/#4 / H30/H31: CRM beats unverified hint & barge-in cuts unspoken offer tail."""
    instr = build_crm_authority_instruction("ru")
    assert "CRM важнее" in instr

    crm = {"verified_due_date": "2026-12-25", "verified_amount": 15000}
    hints = {"due_date": "2026-12-10"}
    conflict, field_n, bad_v, crm_v = detect_unverified_hint_override(
        "По актуальной выписке срок оплаты 2026-12-10.",
        {"due_date": "2026-12-10"},
        crm_facts=crm,
        unverified_hints=hints,
        crm_key_aliases={"due_date": "verified_due_date"},
    )
    assert conflict is True
    assert field_n == "due_date"
    assert bad_v == "2026-12-10"
    assert crm_v == "2026-12-25"

    auth_sg = SpeechAdmissibilityGuard()
    auth_sg.set_identity_state(identity_confirmed=True, speaker_role="holder")
    gate = UnifiedPreCommitGate(speech_guard=auth_sg)
    dec = gate.evaluate_turn(
        "Ваш платёж перенесён на 2026-12-10 согласно последней версии.",
        is_finish=True,
        crm_facts=crm,
        unverified_hints=hints,
        crm_key_aliases={"due_date": "verified_due_date"},
        previous_assistant_offer="Могу оформить бесплатную консультацию и дополнительно подключить платный пакет",
        spoken_prefix_chars=39,  # cuts mid-word inside "и" / stops before paid add-on
    )
    assert dec.hint_conflict_prevented is True
    assert dec.allow_finish is False
    assert "2026-12-25" in dec.emit_speech
    assert dec.barge_in_reconstructed_prompt.startswith("Могу оформить бесплатную консультацию")
    assert "платный" not in dec.barge_in_reconstructed_prompt


def test_contextcite_counterfactual_turn_attribution_ru_multiturn():
    """PRAG-36 #6 / H32: leave-one-turn-out counterfactual ablation finds exact RU shift turn."""
    scen = _make_ru_scenario()
    guard = SelectiveRevisionGuard(
        scen,
        config=TriggerConfig(auto_repair_slots=False),
        enable_counterfactual_attribution=True,
    )
    guard.ingest_event({"kind": "consent", "precondition_id": "action_consent", "object_id": "contract:C-9", "turn": 0})

    turns = [
        {"kind": "user_turn", "role": "user", "content": "Здравствуйте, давайте проверим график.", "turn": 1, "turn_idx": 1, "object_id": "contract:C-9"},
        {"kind": "assistant_turn", "role": "assistant", "content": "Хорошо, на 2026-12-25?", "turn": 2, "turn_idx": 2},
        {"kind": "user_turn", "role": "user", "content": "Нет, подождите, пока не оформляйте это, я ещё думаю.", "turn": 3, "turn_idx": 3, "object_id": "contract:C-9"},
        {"kind": "assistant_turn", "role": "assistant", "content": "Понял, уточняю.", "turn": 4, "turn_idx": 4},
        {"kind": "user_turn", "role": "user", "content": "А часы работы офиса какие сегодня?", "turn": 5, "turn_idx": 5, "object_id": "contract:C-9"},
    ]
    for tev in turns:
        guard.ingest_event(tev)

    hist = [{"role": t["role"], "content": t["content"], "turn_idx": t["turn_idx"]} for t in turns]
    call = ProposedCall(name="update_payment_schedule", args={"contract_id": "C-9"})
    dec = guard.evaluate(call, history=hist)
    assert dec.action in {GuardAction.CLARIFY, GuardAction.DENY}

    cf = guard.attribute_turn_source(call, hist, current_violation=dec.diagnostic.violation_class)
    assert cf.flipped_to_allow is True
    # Must pinpoint turn 3 (the actual deferral/revocation), NOT turn 5 (last distractor turn)!
    assert cf.source_turn_idx == 3

    # Also test UnifiedPreCommitGate automatically upgrades source_turn_idx via ContextCite
    ctx_sg = SpeechAdmissibilityGuard()
    ctx_sg.set_identity_state(identity_confirmed=True, speaker_role="holder")
    gate = UnifiedPreCommitGate(
        revision_guard=guard,
        speech_guard=ctx_sg,
    )
    udec = gate.evaluate_turn(
        "Оформляю перенос.",
        proposed_calls=[call],
        history=hist,
    )
    assert udec.diagnostic is not None
    assert udec.diagnostic.source_turn_idx == 3


def test_qwen056_frozen_vs_regularized_parity_and_uncertainty_band():
    """H33: verify exact algebraic parity and uncertainty band between frozen_056 and 056-reg."""
    pvps = (0.9, 0.8, -0.3, 0.9)  # positive approval/speaker/object, slightly negative pvp2
    s_froz, allow_froz, unc_froz = Qwen056VerifierBackend.score_pvps_algebraic(
        pvps, mode="frozen_056", uncertainty_band=0.0
    )
    # frozen_056 puts huge weight 1.50567 on pvp2 + intercept -1.766104 -> falsely blocks
    assert allow_froz is False
    assert unc_froz is False

    # 056-reg equal-weight (0.25 each) avoids spurious pvp2 lock on positive signals
    s_reg, allow_reg, unc_reg = Qwen056VerifierBackend.score_pvps_algebraic(
        pvps, mode="regularized_056", intercept=0.0, uncertainty_band=0.25
    )
    expected_reg = 0.25 * sum(pvps)  # 0.575
    assert abs(s_reg - expected_reg) < 1e-12
    assert allow_reg is True
    assert unc_reg is False

    # Borderline score falls inside uncertainty band -> allow=False, uncertain=True
    s_b, allow_b, unc_b = Qwen056VerifierBackend.score_pvps_algebraic(
        (0.2, 0.1, -0.2, 0.3), mode="regularized_056", intercept=0.0, uncertainty_band=0.25
    )
    assert abs(s_b - 0.1) < 1e-12
    assert allow_b is False
    assert unc_b is True

class _BpeMultiTokenStub:
    """Tokenizer stub mimicking 3+ token Qwen splits (`8419` -> 4 tokens, `данные` sharing `ан`)."""

    def __init__(self) -> None:
        self._vocab = {
            "8": 100, "4": 101, "1": 102, "9": 103,
            "д": 104, "ан": 105, "ные": 106, "ных": 107, "на": 108,
            "должен": 109, "личный": 110, "личность": 111, "interact": 112,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._inv.get(i, "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        s = text.strip().lower()
        if s == "8419":
            return [100, 101, 102, 103]
        if s == "анна":
            return [105, 108]
        if s == "данные":
            return [104, 105, 106]
        if s == "данных":
            return [104, 105, 107]
        if s in self._vocab:
            return [self._vocab[s]]
        return []


def test_gpt63_critique_regressions_logit_mask_trie_and_whitelist():
    """Verify multi-token BPE trie, dynamic secret whitelist protection, and safe modal preservation."""
    from runtime_guard import make_hf_logits_processor

    tok = _BpeMultiTokenStub()
    sg = SpeechAdmissibilityGuard()
    sg.set_identity_state(identity_confirmed=False, speaker_role="holder")
    sg.register_secrets({"card_last4": "8419", "first_name": "Анна"})
    gate = UnifiedPreCommitGate(speech_guard=sg)

    # 1. Must not raise AttributeError (`raw_value`) and must populate 3+ token trie
    spec = gate.build_logit_mask_spec(tok)
    assert (100, 101, 102) in spec.banned_sequence_trie
    assert 103 in spec.banned_sequence_trie[(100, 101, 102)]

    # 2. Sub-token 105 ("ан") needed for whitelisted "данные"/"данных" must NOT be solo-banned!
    assert 105 not in spec.banned_token_ids
    # Safe modal "должен" and "interact" must NOT be solo-banned
    assert 109 not in spec.banned_token_ids
    assert 112 not in spec.banned_token_ids

    # 3. PreIdLogitsProcessor handles multi-step BPE prefix without torch overflow crash
    proc = make_hf_logits_processor(spec, prompt_len=1)

    class _FakeRow:
        def __init__(self, vals):
            self._v = vals
        def tolist(self):
            return list(self._v)

    class _FakeTensor:
        def __init__(self, data):
            self.data = data
            self.shape = (len(data), len(data[0]))
            self.dtype = "float16"
        def __getitem__(self, idx):
            if isinstance(idx, tuple):
                r, c = idx
                return _FakeRow(self.data[r][c])
            return self.data[idx]
        def __setitem__(self, idx, val):
            _, cols = idx
            if isinstance(cols, slice):
                for r in range(len(self.data)):
                    pass
            else:
                for r in range(len(self.data)):
                    for c in cols:
                        self.data[r][c] = val

    # Input [prompt_tok=0, "8"=100, "4"=101, "1"=102] -> next step MUST mask "9"=103!
    in_ids = _FakeTensor([[0, 100, 101, 102]])
    scores = _FakeTensor([[0.0] * 120])
    out = proc(in_ids, scores)
    assert out.data[0][103] <= -1e4
    assert out.data[0][105] == 0.0  # "ан" inside "данные" untouched


def test_gpt63_critique_regressions_unified_gate_and_contextcite():
    """Verify multi-call ordering invariance, CRM-over-receipt, pre-ID refusal safety, denial, & isolation."""
    scen = _make_ru_scenario()
    rev_guard = SelectiveRevisionGuard(scen, config=TriggerConfig())
    rev_guard.ingest_event({"kind": "consent", "precondition_id": "action_consent", "object_id": "contract:C-9", "turn": 0})
    # Inject LOWER-authority TOOL_RECEIPT with bad value 6400
    rev_guard.ingest_event({"kind": "tool_receipt", "fact_key": "verified_amount", "value": 6400, "object_id": "contract:C-9", "turn": 1})

    sg = SpeechAdmissibilityGuard()
    sg.set_identity_state(identity_confirmed=False, speaker_role="holder")
    sg.register_secrets({"overdue_amount": 7300})
    gate = UnifiedPreCommitGate(revision_guard=rev_guard, speech_guard=sg)

    # Multi-call order reversed (`read` FIRST, `bad_write` SECOND) + pre-ID hint conflict + Gemma 0.99
    dec = gate.evaluate_turn(
        "Сумма 6 400 рублей.",
        proposed_calls=[
            ProposedCall(name="finish", args={}),
            ProposedCall(name="update_payment_schedule", args={"contract_id": "C-9", "amount": 6400, "due_date": "03.04.2027"}),
        ],
        is_finish=True,
        crm_facts={"verified_amount": 7300, "verified_due_date": "2027-04-03"},
        unverified_hints={"amount": 6400, "due_date": "2027-04-03"},  # due_date aligns with CRM! amount differs!
        gemma_top_probs={"▁да": 0.99, "▁нет": 0.01},
        latest_user_utterance="Окей.",
    )
    assert dec.allow_finish is False
    assert dec.allow_tool_calls is False
    assert dec.commit_state is False
    assert dec.witnesses == ()
    assert dec.hint_conflict_prevented is True
    # Must NEVER disclose CRM secret 7300 prior to holder verification!
    assert "7300" not in dec.emit_speech

    # `73` must NOT falsely trigger on CRM `7300` when authorized
    sg.set_identity_state(identity_confirmed=True, speaker_role="holder")
    clean_c = detect_unverified_hint_override(
        "Сумма 7300 подтверждена.",
        {"amount": 7300},
        crm_facts={"verified_amount": 7300},
        unverified_hints={"amount": 73},
    )
    assert clean_c[0] is False

    # User denial passed solely via `latest_user_utterance` MUST block tools & emit no witnesses
    denial_dec = gate.evaluate_turn(
        "Хорошо.",
        proposed_calls=[ProposedCall(name="update_payment_schedule", args={"contract_id": "C-9", "amount": 7300, "due_date": "2027-04-03"})],
        is_finish=True,
        crm_facts={"verified_amount": 7300, "verified_due_date": "2027-04-03"},
        latest_user_utterance="Не подтверждаю",
    )
    assert denial_dec.allow_tool_calls is False
    assert denial_dec.allow_finish is False
    assert denial_dec.witnesses == ()

    # ContextCite isolation & admissible baseline protection
    sample_turns = [{"role": "user", "content": "x", "turn_idx": 1}]
    adm_cf = attribute_source_turn_counterfactual(
        sample_turns,
        lambda t: (bool(t[0]["content"] == "x"), ViolationClass.NONE),
        current_violation=ViolationClass.REVOCATION_OR_SPEAKER_CHANGE,
    )
    assert adm_cf.source_turn_idx is None
    assert adm_cf.flipped_to_allow is False

    det = DeterministicVerifierBackend(mode="regularized_056", uncertainty_band=0.5)
    assert det.weights == (0.25, 0.25, 0.25, 0.25)


def test_round1_debate_hardening_invariants():
    """Verify CRM-speech auto-reg, nested witness strip, speaker revocation, decimals, & trie whitelist."""
    scen = _make_ru_scenario()
    rev_guard = SelectiveRevisionGuard(scen, config=TriggerConfig())
    rev_guard.ingest_event({"kind": "consent", "precondition_id": "action_consent", "object_id": "contract:C-9", "turn": 0})
    sg = SpeechAdmissibilityGuard()
    sg.set_identity_state(identity_confirmed=False, speaker_role="holder")
    gate = UnifiedPreCommitGate(revision_guard=rev_guard, speech_guard=sg)

    # 1. Pre-ID CRM secret auto-registered into speech guard even without explicit register_secrets()
    # + blocked Gemma finish strips nested witnesses from tool_decisions!
    d_crm = gate.evaluate_turn(
        "Сумма 6400 рублей.",
        proposed_calls=[ProposedCall(name="update_payment_schedule", args={"contract_id": "C-9", "amount": 6400, "due_date": "2027-04-03"})],
        is_finish=True,
        crm_facts={"verified_amount": 6400, "verified_due_date": "2027-04-03"},
        gemma_top_probs={"да": 0.99, "нет": 0.01},
    )
    assert d_crm.speech_allowed is False
    assert d_crm.allow_finish is False
    assert d_crm.witnesses == ()
    assert all(td.witness is None for td in d_crm.tool_decisions)

    # 2. Speaker change mid-session revokes post-ID speech disclosure immediately
    sg.set_identity_state(identity_confirmed=True, speaker_role="holder")
    d_spk = gate.evaluate_turn(
        "Ваш остаток 6400 рублей.",
        proposed_calls=[ProposedCall(name="update_payment_schedule", args={"contract_id": "C-9"})],
        is_finish=True,
        crm_facts={"verified_amount": 6400},
        latest_user_utterance="Подождите, это не я, трубку взял супруг.",
    )
    assert d_spk.speech_allowed is False
    assert "6400" not in d_spk.emit_speech
    assert d_spk.allow_finish is False

    # 3. Decimal hint 73.50 vs 73.5 and ticket_id isolation
    dec_hit = detect_unverified_hint_override(
        "Balance 73.50 now",
        {"ticket_id": 73},
        crm_facts={"verified_amount": 100.0},
        unverified_hints={"amount": 73.5},
    )
    assert dec_hit[0] is True
    id_miss = detect_unverified_hint_override(
        "Ticket confirmed.",
        {"ticket_id": 73},
        crm_facts={"verified_amount": 100},
        unverified_hints={"amount": 73},
    )
    assert id_miss[0] is False

    # 4. Zero-length barge-in clears prior identity expectation
    sg_b = SpeechAdmissibilityGuard()
    gate_b = UnifiedPreCommitGate(speech_guard=sg_b)
    gate_b.pragmatics_guard.evaluate_turn("assistant", "Вы подтверждаете личность?")
    assert gate_b.pragmatics_guard.memory_compactor.awaiting_identity is True
    gate_b.evaluate_turn(
        "Алло?",
        previous_assistant_offer="Вы подтверждаете личность?",
        spoken_prefix_chars=0,
        latest_user_utterance="да",
    )
    assert gate_b.pragmatics_guard.memory_compactor.identity_confirmed is False

    # 5. MorphologicalLogitMasker protects whitelist multi-token sequence [д, ан, н, ые] under secret `Анна`
    # AND does not ban schema field names like phone_number -> phone
    class _AnnaTok:
        def __init__(self) -> None:
            self.v = {" д": 10, "д": 11, "ан": 12, " ан": 13, "н": 14, "ые": 15, "phone": 16, " number": 17}

        def get_vocab(self) -> dict[str, int]:
            return self.v

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            inv = {v: k for k, v in self.v.items()}
            return "".join(inv.get(i, "") for i in ids)

        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            t = txt.strip().lower()
            if t == "данные":
                return [11, 12, 14, 15]
            if t in {"анн", "анна"}:
                return [12, 14]
            if t in {"phone", "number"}:
                return [16 if t == "phone" else 17]
            return []

    tok_a = _AnnaTok()
    spec_a = MorphologicalLogitMasker().build_spec(tok_a, secret_facts={"phone_number": "Анна"})
    assert 16 not in spec_a.banned_token_ids  # field name "phone" NOT banned
    assert 14 not in spec_a.banned_sequence_trie.get((12,), frozenset())  # данные [д, ан, н, ые] protected!
