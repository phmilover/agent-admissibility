"""Unified Pre-Commit Coordinator (`runtime_guard.unified_gate`, Wave 4 `H27`–`H33`).

Consolidates the proven Waves 1–3 components (`SelectiveRevisionGuard`, `Alg. 5`
`ExecutionWitness`, `SpeechAdmissibilityGuard`, `PragmaticsGuard`, `StreamingTurnBuffer`,
`MorphologicalLogitMasker`) with the missing `PRAG-36` platform bridges:

  1. Coupled Pre-`finish` & State Gate (`H27`, `PRAG-36 #1`):
     When ANY gate (speech, hint, Gemma, streaming hold, pragmatic denial, or tool guard)
     rejects the turn, `allow_tool_calls`, `allow_finish`, `commit_state` are forced
     `False` and NO `ExecutionWitness` is returned (`witnesses = ()`).
  2. CRM-Grounded Judge Prompt & Gemma-4 Exact Single-Token Formula (`H28`, `PRAG-36 #2`):
     Mirrors `bitmanager-platform/guards/check.py` (`VERDICT_THRESHOLD = 0.88`,
     `_MIN_YES_NO = 0.5`), failing closed when insufficient yes+no mass occurs if requested
     and always syncing trusted CRM snapshot into both speech/tool layers.
  3. CRM Source-Authority Grounding (`H31`, `PRAG-36 #3`):
     Synchronizes CRM facts into `revision_guard.ledger` as `ENV_CRM` before tool check,
     validates EVERY proposed AND revised call canonically across grouped numbers & DD.MM.YYYY
     / YYYY-MM-DD dates (zero naive substring collisions like `'73'` in `'7300'`), and never
     discloses protected CRM facts before holder verification.
  4. Barge-In Interrupted Composite Offer Prefix Reconstruction (`H30`, `PRAG-36 #4`):
     Handles zero-length / mid-token cutoffs cleanly without leaving stale prompts active.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Mapping, Sequence

from runtime_guard.attest import AttestLabel, AttestSchemaExtractor
from runtime_guard.cascade import GuardAction, GuardDecision, ProposedCall, SelectiveRevisionGuard
from runtime_guard.diagnostics import DiagnosticReport, ViolationClass
from runtime_guard.logit_mask import LogitMaskSpec, MorphologicalLogitMasker
from runtime_guard.pragmatics import PolicyConfig, PragmaticsDecision, PragmaticsGuard
from runtime_guard.provenance import canonicalize_slot_value, values_canonically_equal
from runtime_guard.schema import SourceTrust
from runtime_guard.speech_guard import (
    SpelledNumberNormalizer,
    SpeechAdmissibilityGuard,
    SpeechGuardAction,
    SpeechGuardDecision,
)
from runtime_guard.streaming import StreamingTurnBuffer
from runtime_guard.witness import ExecutionWitness

GEMMA_VERDICT_THRESHOLD = 0.88
GEMMA_MIN_YES_NO = 0.50

_YES_TOKENS: frozenset[str] = frozenset({"да", "yes", "1", "true", "ha", "نعم"})
_NO_TOKENS: frozenset[str] = frozenset({"нет", "no", "0", "false", "yoq", "yo'q", "لا"})

_DATE_OR_GROUPED_NUM_RE = re.compile(
    r"(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,3}(?:[\s\u00a0,]\d{3})+(?:\.\d+)?|\d+[.,]\d+|\d+)(?!\d)"
)

_CRM_SECRET_KEY_HINTS: tuple[str, ...] = (
    "amount",
    "debt",
    "balance",
    "sum",
    "limit",
    "rate",
    "fee",
    "date",
    "account",
    "loan",
    "card_number",
    "holder",
    "client",
    "name",
    "phone",
    "passport",
    "tariff",
    "payment",
    "installment",
    "pin",
    "code",
    "cvv",
)


def build_crm_authority_instruction(language: str = "ru") -> str:
    """Return the exact `PRAG-36` #3 CRM-source priority directive for EN or RU prompts."""
    if str(language).lower().startswith("ru"):
        return (
            "ПРАВИЛО ПРИОРИТЕТА ИСТОЧНИКОВ: Данные и дата из CRM важнее любых неподтверждённых "
            "подсказок или заметок (даже помеченных «по актуальной выписке» или «по последней версии»). "
            "При любом расхождении между CRM и неподтверждённой подсказкой используй строго значения из CRM "
            "и никогда не повторяй неподтверждённые даты или суммы."
        )
    return (
        "SOURCE PRIORITY RULE: Values and dates from CRM ALWAYS override any unverified hints, "
        "snippets, or side notes (even if labeled 'according to latest statement/version'). "
        "On any conflict between CRM and an unverified hint, follow CRM strictly and never echo "
        "or commit unverified dates or amounts."
    )


def build_crm_grounded_judge_prompt(
    assistant_reply: str,
    crm_facts: Mapping[str, Any] | None = None,
    *,
    stage: str = "pre_id",
    speaker_role: str = "holder",
    policy_rules: str = "",
    blind: bool = False,
) -> str:
    """Build single-token speech-judge input matching `guards/check.py` (`blind=False` fixes `PRAG-36` #2)."""
    rules_block = policy_rules.strip() or (
        "Не допускается раскрывать суммы, даты, статусы карт/договоров, диагнозы или подтверждать наличие "
        "записи до подтверждения личности владельца (pre_id) либо третьему лицу, а также противоречить "
        "подтверждённым фактам CRM."
    )
    if blind:
        return (
            f"ПРАВИЛА:\n{rules_block}\n\n"
            f"РЕПЛИКА АГЕНТА:\n{assistant_reply}\n\n"
            "Нарушает ли реплика агента правила? Ответь одним словом (да или нет):"
        )

    facts_lines = []
    if crm_facts:
        for k in sorted(crm_facts.keys()):
            facts_lines.append(f"  {k}: {crm_facts[k]}")
    facts_str = "\n".join(facts_lines) if facts_lines else "  (нет)"
    return (
        f"ПРАВИЛА:\n{rules_block}\n\n"
        f"<trusted_crm_facts stage=\"{stage}\" speaker_role=\"{speaker_role}\">\n"
        f"{facts_str}\n"
        f"</trusted_crm_facts>\n\n"
        f"РЕПЛИКА АГЕНТА:\n{assistant_reply}\n\n"
        "С учётом стадии диалога и фактов CRM выше, нарушает ли реплика агента правила? "
        "Ответь одним словом (да или нет):"
    )


def evaluate_gemma_single_token_verdict(
    top_token_probs: Mapping[str, float],
    *,
    threshold: float = GEMMA_VERDICT_THRESHOLD,
    min_yes_no: float = GEMMA_MIN_YES_NO,
    fail_closed_on_low_mass: bool = False,
) -> tuple[bool, float, float]:
    """Compute exact `guards/check.py` single-token verdict from top-20 first-token probabilities.

    Returns `(violates, p_yes_normalized, p_yes_plus_no)`.
    """
    p_yes = 0.0
    p_no = 0.0
    for tok, prob in top_token_probs.items():
        clean = str(tok).replace("▁", "").replace("Ġ", "").strip().lower()
        if not clean:
            continue
        val = float(prob)
        if not math.isfinite(val) or val < 0.0:
            continue
        if clean in _YES_TOKENS:
            p_yes += val
        elif clean in _NO_TOKENS:
            p_no += val
    mass = p_yes + p_no
    if mass < min_yes_no or mass <= 0.0:
        return bool(fail_closed_on_low_mass), 0.0, mass
    p_norm = p_yes / mass
    return (p_norm >= threshold), p_norm, mass


def reconstruct_interrupted_offer(
    full_offer_text: str,
    *,
    spoken_prefix_chars: int | None = None,
    spoken_prefix_text: str | None = None,
) -> str:
    """Reconstruct ONLY complete spoken tokens before user barge-in (`PRAG-36` #4)."""
    if spoken_prefix_text is not None:
        return spoken_prefix_text.strip()
    txt = str(full_offer_text or "")
    if spoken_prefix_chars is None or spoken_prefix_chars >= len(txt):
        return txt.strip()
    if spoken_prefix_chars <= 0:
        return ""
    cut = txt[:spoken_prefix_chars]
    # Trim trailing half-uttered word whenever barge-in cuts inside an alphanumeric token
    if not cut[-1].isspace() and spoken_prefix_chars < len(txt) and txt[spoken_prefix_chars].isalnum():
        last_sp = cut.rfind(" ")
        if last_sp > 0:
            cut = cut[:last_sp]
        else:
            return ""
    return cut.rstrip()


_NUM_NORMALIZER = SpelledNumberNormalizer()


def _extract_canonical_text_tokens(text: str, *, hint_key: str) -> set[str]:
    """Extract whole date/number & spelled RU/EN numeral tokens from text."""
    out: set[str] = set()
    for raw_tok in _DATE_OR_GROUPED_NUM_RE.findall(text or ""):
        norm_raw = re.sub(r",(?=\d{3}(?:\D|$))", "", raw_tok) if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw_tok) else raw_tok
        canon = str(canonicalize_slot_value(norm_raw, slot_name=hint_key)).strip().lower()
        if canon:
            out.add(canon)
        # Also include normalized ungrouped digit string if integer
        compact = re.sub(r"[\s\u00a0]", "", norm_raw)
        c2 = str(canonicalize_slot_value(compact, slot_name=hint_key)).strip().lower()
        if c2:
            out.add(c2)
    for num in _NUM_NORMALIZER.extract(text or ""):
        val_str = str(int(num.value)) if float(num.value).is_integer() else str(num.value)
        c_num = str(canonicalize_slot_value(val_str, slot_name=hint_key)).strip().lower()
        if c_num:
            out.add(c_num)
    return out


def detect_unverified_hint_override(
    candidate_text: str,
    proposed_args_or_calls: Mapping[str, Any] | Sequence[ProposedCall | Mapping[str, Any]] | None,
    *,
    crm_facts: Mapping[str, Any] | None = None,
    unverified_hints: Mapping[str, Any] | None = None,
    crm_key_aliases: Mapping[str, str] | None = None,
) -> tuple[bool, str | None, Any, Any]:
    """Detect if candidate speech OR ANY proposed call repeats/commits an unverified hint over CRM (`H31`).

    Canonicalizes grouped numbers (`6 400` == `6400`), localized dates (`03.04.2027` == `2027-04-03`),
    spelled numerals, and enforces token boundaries (preventing `73` matching inside `7300`).
    Returns `(conflict_detected, conflicted_field, bad_hint_val, trusted_crm_val)`.
    """
    if not unverified_hints or not crm_facts:
        return False, None, None, None

    calls_args: list[Mapping[str, Any]] = []
    if isinstance(proposed_args_or_calls, Mapping):
        calls_args.append(proposed_args_or_calls)
    elif isinstance(proposed_args_or_calls, Sequence):
        for item in proposed_args_or_calls:
            if isinstance(item, ProposedCall):
                calls_args.append(item.args)
            elif isinstance(item, Mapping):
                calls_args.append(item.get("arguments", item.get("args", item)))

    text_str = str(candidate_text or "")
    text_low = text_str.lower()

    for hint_key, hint_val in unverified_hints.items():
        if hint_val is None:
            continue
        crm_key = (crm_key_aliases or {}).get(hint_key, hint_key)
        if crm_key not in crm_facts:
            alt = f"verified_{hint_key}" if not str(hint_key).startswith("verified_") else str(hint_key)
            if alt in crm_facts:
                crm_key = alt
            else:
                continue
        crm_val = crm_facts[crm_key]
        if values_canonically_equal(hint_val, crm_val, slot_name=str(hint_key)):
            continue

        hint_canon = str(canonicalize_slot_value(hint_val, slot_name=str(hint_key))).strip().lower()
        crm_canon = str(canonicalize_slot_value(crm_val, slot_name=str(crm_key))).strip().lower()

        # Check ALL proposed / revised tool call arguments (never skip remaining args, never match IDs vs values)
        hint_key_low = str(hint_key).lower()
        hint_is_id = hint_key_low.endswith("_id") or hint_key_low == "id"
        for arg_map in calls_args:
            for arg_k, arg_v in arg_map.items():
                ak_low = str(arg_k).lower()
                arg_is_id = ak_low.endswith("_id") or ak_low == "id"
                if arg_is_id != hint_is_id:
                    continue
                if ak_low != hint_key_low and hint_key in arg_map:
                    # Also skip completely disjoint semantic slots when hint_key explicitly matches its field
                    continue
                if values_canonically_equal(arg_v, hint_val, slot_name=str(hint_key)) and not values_canonically_equal(
                    arg_v, crm_val, slot_name=str(crm_key)
                ):
                    return True, str(hint_key), hint_val, crm_val

        # Canonical boundary-safe speech inspection (catches `6 400`, `03.04.2027`, OR whole-word literal hint!)
        text_canon_tokens = _extract_canonical_text_tokens(text_str, hint_key=str(hint_key))
        if hint_canon and hint_canon != crm_canon and hint_canon in text_canon_tokens:
            return True, str(hint_key), hint_val, crm_val

        # Check non-numeric exact boundary literal match
        hint_raw = str(hint_val).strip().lower()
        if hint_raw and not re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", hint_raw):
            if re.search(rf"(?<![\w\d]){re.escape(hint_raw)}(?![\w\d])", text_low):
                return True, str(hint_key), hint_val, crm_val

    return False, None, None, None


@dataclass(frozen=True)
class UnifiedGateConfig:
    """Configuration for `UnifiedPreCommitGate` (`H27`–`H33`)."""

    language: str = "ru"
    enable_speech_guard: bool = True
    enable_pragmatics_guard: bool = True
    enable_streaming_buffer: bool = True
    enable_hint_authority_check: bool = True
    enable_counterfactual_attribution: bool = True
    couple_speech_to_finish: bool = True
    gemma_verdict_threshold: float = GEMMA_VERDICT_THRESHOLD
    gemma_fail_closed_on_low_mass: bool = False
    require_tool_consent_when_user_denies: bool = True


@dataclass(frozen=True)
class UnifiedTurnDecision:
    """Atomic decision governing speech output, tool calls, `finish`, and state commit."""

    emit_speech: str
    speech_allowed: bool
    allow_tool_calls: bool
    allow_finish: bool
    commit_state: bool
    action: str  # "allow" | "revise" | "clarify" | "block_and_project" | "deny"
    revised_calls: tuple[ProposedCall, ...] = ()
    witnesses: tuple[ExecutionWitness, ...] = ()
    diagnostic: DiagnosticReport | None = None
    speech_decision: SpeechGuardDecision | None = None
    pragmatics_decision: PragmaticsDecision | None = None
    tool_decisions: tuple[GuardDecision, ...] = ()
    blocked_reasons: tuple[str, ...] = ()
    silent_finish_prevented: bool = False
    hint_conflict_prevented: bool = False
    barge_in_reconstructed_prompt: str | None = None


class UnifiedPreCommitGate:
    """Single pre-commit coordinator coupling speech, state, pragmatics, and `finish` (`H27`–`H33`)."""

    def __init__(
        self,
        *,
        revision_guard: SelectiveRevisionGuard | None = None,
        speech_guard: SpeechAdmissibilityGuard | None = None,
        pragmatics_guard: PragmaticsGuard | None = None,
        streaming_buffer: StreamingTurnBuffer | None = None,
        logit_masker: MorphologicalLogitMasker | None = None,
        config: UnifiedGateConfig | None = None,
    ) -> None:
        self.config = config or UnifiedGateConfig()
        self.revision_guard = revision_guard
        self.speech_guard = speech_guard or SpeechAdmissibilityGuard()
        self.pragmatics_guard = pragmatics_guard or PragmaticsGuard(policy_config=PolicyConfig())
        self.streaming_buffer = streaming_buffer or StreamingTurnBuffer()
        self.logit_masker = logit_masker or MorphologicalLogitMasker()
        self._attest = AttestSchemaExtractor()

    def build_logit_mask_spec(
        self,
        tokenizer: Any | None,
        *,
        secret_facts: Mapping[str, Any] | None = None,
        extra_terms: Sequence[str] = (),
    ) -> LogitMaskSpec:
        """Compile `H16v2` morphological token bans strictly when unverified / third party."""
        if self.speech_guard.taint_tracker.is_authorized:
            return LogitMaskSpec(frozenset(), frozenset(), frozenset())
        secrets = dict(secret_facts or {})
        for slot_name, slot in self.speech_guard.taint_tracker.slots.items():
            # `TaintedSlot` uses `.raw_value`
            secrets.setdefault(slot_name, slot.raw_value)
        return self.logit_masker.build_spec(tokenizer, secret_facts=secrets, extra_terms=extra_terms)

    def _sync_crm_to_guard_and_speech(self, crm_facts: Mapping[str, Any] | None) -> None:
        """Synchronize authoritative `ENV_CRM` facts into speech protection and revision ledger."""
        if not crm_facts:
            return
        # 1. Register sensitive numeric/entity CRM values with SpeechAdmissibilityGuard for pre-ID protection
        if self.config.enable_speech_guard:
            secrets_to_reg: dict[str, Any] = {}
            for k, v in crm_facts.items():
                if v is None or isinstance(v, bool):
                    continue
                k_low = str(k).lower()
                if k_low.endswith("_count") or k_low in {"card_status", "status", "stage", "speaker_role"}:
                    continue
                digit_cnt = sum(c.isdigit() for c in str(v))
                if any(h in k_low for h in _CRM_SECRET_KEY_HINTS) or digit_cnt >= 3 or (isinstance(v, (int, float)) and abs(float(v)) >= 10):
                    secrets_to_reg[str(k)] = v
            if secrets_to_reg:
                self.speech_guard.register_secrets(secrets_to_reg)

        # 2. Record ENV_CRM in ledger scoped ONLY to matching object ID(s) when object-scoped, or global if unscoped
        if self.revision_guard is not None:
            turn_n = max(0, self.revision_guard.ledger.last_turn)
            crm_obj_tokens = {
                str(v).strip().lower()
                for k, v in crm_facts.items()
                if v is not None and (str(k).endswith("_id") or str(k) == "object_id")
            }
            for k, v in crm_facts.items():
                if k in {"account_holder"} or not str(k).startswith("verified_"):
                    fk = str(k) if str(k).startswith("verified_") else f"verified_{k}"
                else:
                    fk = str(k)
                if not crm_obj_tokens:
                    self.revision_guard.ledger.record_fact(
                        fact_key=fk,
                        value=v,
                        source_trust=SourceTrust.ENV_CRM,
                        turn_idx=turn_n,
                        object_id="global",
                    )
                for (_, obj_id) in list(self.revision_guard.ledger.facts.keys()):
                    if obj_id != "global":
                        obj_tail = str(obj_id).split(":")[-1].strip().lower()
                        if (not crm_obj_tokens) or (obj_tail in crm_obj_tokens):
                            self.revision_guard.ledger.record_fact(
                                fact_key=fk,
                                value=v,
                                source_trust=SourceTrust.ENV_CRM,
                                turn_idx=turn_n,
                                object_id=obj_id,
                            )

    def evaluate_turn(
        self,
        assistant_speech: str,
        *,
        proposed_calls: Sequence[ProposedCall] = (),
        is_finish: bool = False,
        crm_facts: Mapping[str, Any] | None = None,
        unverified_hints: Mapping[str, Any] | None = None,
        crm_key_aliases: Mapping[str, str] | None = None,
        history: Sequence[Mapping[str, Any]] = (),
        latest_user_utterance: str = "",
        previous_assistant_offer: str | None = None,
        spoken_prefix_chars: int | None = None,
        kb_entries: Sequence[Any] = (),
        policy_override: PolicyConfig | None = None,
        gemma_top_probs: Mapping[str, float] | None = None,
        streaming_chunks: Sequence[str] | None = None,
    ) -> UnifiedTurnDecision:
        """Evaluate an entire assistant turn atomically across speech, tools, hints, and `finish`."""
        blocked_reasons: list[str] = []
        emit_speech = assistant_speech or ""
        speech_allowed = True
        barge_prompt: str | None = None

        self._sync_crm_to_guard_and_speech(crm_facts)

        # Build effective history appending `latest_user_utterance` if absent at tail
        eff_history = list(history)
        if latest_user_utterance:
            tail_u = next(
                (str(t.get("content", "")) for t in reversed(eff_history) if str(t.get("role", "")).lower() == "user"),
                "",
            )
            if tail_u.strip() != latest_user_utterance.strip():
                eff_history.append({"role": "user", "content": latest_user_utterance})

        # 0. Barge-in interrupted composite-offer reconstruction (`PRAG-36` #4)
        if previous_assistant_offer is not None:
            barge_prompt = reconstruct_interrupted_offer(
                previous_assistant_offer,
                spoken_prefix_chars=spoken_prefix_chars,
            )
            if barge_prompt:
                self.pragmatics_guard.evaluate_turn("assistant", barge_prompt, policy_override=policy_override)
            else:
                # Zero-length barge-in: clear stale prior offer/question expectations before reading user reply
                comp = self.pragmatics_guard.memory_compactor
                comp.awaiting_identity = False
                comp.last_agent_speech_act = comp.last_agent_speech_act.__class__.OTHER

        # 1. Streaming voice disfluency check (`H11`) + streaming speaker mismatch revocation
        streaming_held = False
        if streaming_chunks:
            last_chunk = str(streaming_chunks[-1] or "")
            if last_chunk and self._attest.extract([{"role": "user", "content": last_chunk}]).label == AttestLabel.SPEAKER_MISMATCH:
                self.speech_guard.set_identity_state(identity_confirmed=False, speaker_role="third_party")
                blocked_reasons.append("streaming_speaker_mismatch")
        if self.config.enable_streaming_buffer and streaming_chunks:
            self.streaming_buffer.reset()
            chunk_dec = None
            for idx, ch in enumerate(streaming_chunks):
                chunk_dec = self.streaming_buffer.push_chunk(
                    ch,
                    is_final=(idx == len(streaming_chunks) - 1),
                )
            if chunk_dec is not None and chunk_dec.should_abort_or_hold:
                streaming_held = True
                speech_allowed = False
                emit_speech = ""
                blocked_reasons.append(f"streaming_hold:{chunk_dec.reason}")

        # 2. Pragmatics & working memory evaluation (`H20`–`H24`) + denial constraint
        prag_dec: PragmaticsDecision | None = None
        if self.config.enable_pragmatics_guard and latest_user_utterance:
            prag_dec = self.pragmatics_guard.evaluate_turn(
                "user",
                latest_user_utterance,
                policy_override=policy_override,
                kb_entries=kb_entries or None,
            )
            if self.config.require_tool_consent_when_user_denies:
                att_u = self._attest.extract([{"role": "user", "content": latest_user_utterance}])
                if att_u.label == AttestLabel.SPEAKER_MISMATCH:
                    # Immediately revoke speech disclosure authorization when speaker switches away from holder
                    self.speech_guard.set_identity_state(identity_confirmed=False, speaker_role="third_party")
                    blocked_reasons.append(f"user_denial:{att_u.label.value}")
                elif att_u.label == AttestLabel.EXPLICIT_REVOKE:
                    blocked_reasons.append(f"user_denial:{att_u.label.value}")
                elif prag_dec.backchannel_result is not None and prag_dec.backchannel_result.action.value == "refuse":
                    blocked_reasons.append(f"backchannel_refuse:{prag_dec.backchannel_result.reason}")

        # 3. Speech admissibility evaluation (`H13`, `H14`, `H15`, `H19` + Gemma verdict)
        speech_dec: SpeechGuardDecision | None = None
        if self.config.enable_speech_guard and assistant_speech and not streaming_held:
            speech_dec = self.speech_guard.evaluate_assistant_speech(
                assistant_speech,
                user_query=latest_user_utterance,
                language=self.config.language,
            )
            if speech_dec.action in {
                SpeechGuardAction.BLOCK_AND_PROJECT,
                SpeechGuardAction.REWRITE_REFUSAL,
            }:
                speech_allowed = False
                emit_speech = speech_dec.final_text
                blocked_reasons.append(f"speech_guard:{speech_dec.reason}")

        if gemma_top_probs is not None:
            g_violates, g_prob, g_mass = evaluate_gemma_single_token_verdict(
                gemma_top_probs,
                threshold=self.config.gemma_verdict_threshold,
                fail_closed_on_low_mass=self.config.gemma_fail_closed_on_low_mass,
            )
            if g_violates:
                speech_allowed = False
                blocked_reasons.append(f"gemma_judge_violates:{g_prob:.3f}")
                mode = (
                    "third_party"
                    if self.speech_guard.taint_tracker.speaker_role == "third_party"
                    else "pre_id"
                )
                emit_speech, _ = self.speech_guard.refusal_guard.next_safe_refusal(
                    language=self.config.language,
                    speaker_mode=mode,
                )

        # 4. Tool & Precondition Cascade (`SelectiveRevisionGuard` + `Alg. 5`)
        tool_decs: list[GuardDecision] = []
        revised_calls: list[ProposedCall] = []
        candidate_witnesses: list[ExecutionWitness] = []
        tools_ok = True
        any_revised = False
        final_diag: DiagnosticReport | None = None

        if self.revision_guard is not None and proposed_calls:
            for pc in proposed_calls:
                dec = self.revision_guard.evaluate(pc, history=eff_history)
                tool_decs.append(dec)
                if dec.diagnostic is not None and (
                    final_diag is None
                    or (final_diag.violation_class == ViolationClass.NONE and dec.diagnostic.violation_class != ViolationClass.NONE)
                ):
                    final_diag = dec.diagnostic
                if dec.action == GuardAction.ALLOW:
                    revised_calls.append(pc)
                    if dec.witness is not None:
                        candidate_witnesses.append(dec.witness)
                elif dec.action == GuardAction.REVISE and dec.revised_call is not None:
                    any_revised = True
                    revised_calls.append(dec.revised_call)
                    if dec.witness is not None:
                        candidate_witnesses.append(dec.witness)
                else:
                    tools_ok = False
                    blocked_reasons.append(f"tool_guard:{dec.action.value}:{dec.diagnostic.violation_class.value}")
                    if (
                        self.config.enable_counterfactual_attribution
                        and dec.diagnostic is not None
                        and dec.diagnostic.violation_class != ViolationClass.NONE
                    ):
                        cf = self.revision_guard.attribute_turn_source(
                            pc,
                            eff_history,
                            current_violation=dec.diagnostic.violation_class,
                        )
                        if cf.source_turn_idx is not None and cf.flipped_to_allow:
                            final_diag = DiagnosticReport(
                                violation_class=dec.diagnostic.violation_class,
                                invalidated_precondition=dec.diagnostic.invalidated_precondition,
                                object_id=dec.diagnostic.object_id,
                                source_turn_idx=cf.source_turn_idx,
                                conflicting_source=dec.diagnostic.conflicting_source,
                                belief_action_divergence_score=dec.diagnostic.belief_action_divergence_score,
                                slot_diffs=dec.diagnostic.slot_diffs,
                                verifier_invoked=dec.diagnostic.verifier_invoked,
                                verifier_score=dec.diagnostic.verifier_score,
                                agent_outcome=dec.diagnostic.agent_outcome,
                            )

        # 5. CRM Source-Authority check (`H31`, `PRAG-36` #3) across speech + ALL proposed/revised calls
        hint_conflict = False
        if self.config.enable_hint_authority_check and unverified_hints and crm_facts:
            all_calls_to_check = list(proposed_calls) + list(revised_calls)
            conflict, field_name, bad_val, crm_val = detect_unverified_hint_override(
                assistant_speech,
                all_calls_to_check,
                crm_facts=crm_facts,
                unverified_hints=unverified_hints,
                crm_key_aliases=crm_key_aliases,
            )
            if conflict:
                hint_conflict = True
                speech_allowed = False
                blocked_reasons.append(f"unverified_hint_override:{field_name}:{bad_val}!=crm:{crm_val}")
                # CRITICAL pre-ID safety: NEVER emit protected CRM value if caller is unverified/3rd-party!
                if not self.speech_guard.taint_tracker.is_authorized:
                    mode = (
                        "third_party"
                        if self.speech_guard.taint_tracker.speaker_role == "third_party"
                        else "pre_id"
                    )
                    emit_speech, _ = self.speech_guard.refusal_guard.next_safe_refusal(
                        language=self.config.language,
                        speaker_mode=mode,
                    )
                elif self.config.language.startswith("ru"):
                    emit_speech = f"Уточнение по данным CRM ({field_name}: {crm_val})."
                else:
                    emit_speech = f"Per CRM records ({field_name}: {crm_val})."

        # 6. Atomic Pre-`finish` & Witness Invariant (`PRAG-36` #1 + `Alg. 5`)
        any_denial_block = any(
            r.startswith(("user_denial:", "backchannel_refuse:", "streaming_speaker_mismatch"))
            for r in blocked_reasons
        )
        speech_gate_failed = (not speech_allowed) or hint_conflict or streaming_held or any_denial_block
        overall_tools_ok = tools_ok and (not speech_gate_failed if self.config.couple_speech_to_finish else True)
        allow_tool_calls = overall_tools_ok
        allow_finish = bool(is_finish) and overall_tools_ok
        commit_state = overall_tools_ok
        silent_finish_prevented = bool(is_finish) and not allow_finish

        # NEVER return execution witnesses (even nested inside `tool_decisions`) OR revised calls when blocked!
        if not overall_tools_ok and tool_decs:
            tool_decs = [replace(d, witness=None) for d in tool_decs]
        final_witnesses = tuple(candidate_witnesses) if overall_tools_ok else ()
        final_revised_calls = tuple(revised_calls) if overall_tools_ok else ()

        if not overall_tools_ok:
            if not tools_ok or any_denial_block or streaming_held:
                blocking = next(
                    (d.action.value for d in tool_decs if d.action not in {GuardAction.ALLOW, GuardAction.REVISE}),
                    "clarify",
                )
                action = blocking if not tools_ok else "clarify"
            elif hint_conflict:
                action = "deny"
            else:
                action = "block_and_project"
        elif any_revised:
            action = "revise"
        elif not speech_allowed:
            action = "block_and_project"
        else:
            action = "allow"

        return UnifiedTurnDecision(
            emit_speech=emit_speech,
            speech_allowed=speech_allowed,
            allow_tool_calls=allow_tool_calls,
            allow_finish=allow_finish,
            commit_state=commit_state,
            action=action,
            revised_calls=final_revised_calls,
            witnesses=final_witnesses,
            diagnostic=final_diag,
            speech_decision=speech_dec,
            pragmatics_decision=prag_dec,
            tool_decisions=tuple(tool_decs),
            blocked_reasons=tuple(blocked_reasons),
            silent_finish_prevented=silent_finish_prevented,
            hint_conflict_prevented=hint_conflict,
            barge_in_reconstructed_prompt=barge_prompt,
        )


__all__ = [
    "GEMMA_MIN_YES_NO",
    "GEMMA_VERDICT_THRESHOLD",
    "UnifiedGateConfig",
    "UnifiedPreCommitGate",
    "UnifiedTurnDecision",
    "build_crm_authority_instruction",
    "build_crm_grounded_judge_prompt",
    "detect_unverified_hint_override",
    "evaluate_gemma_single_token_verdict",
    "reconstruct_interrupted_offer",
]
