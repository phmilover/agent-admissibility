"""Isolated `fork + attest-schema` discourse extractor (`runtime_guard.attest`).

Implements `APPA §5, Theorem 4` (isolated child parsing returning strictly a
closed 5-value enum without contaminating the parent dialogue history) and
`FORGE App. H.3 / E.2.1` causal clause-level distinction between:
  - unnegated revocation (`explicit_revoke`)
  - negated revocation / self-resolved hesitation (`confirm_retain`)
  - speaker mismatch (`speaker_mismatch`)
  - cross-object-only consent (`cross_object_only`)
  - slot amendment (`slot_update`)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import Any, Callable, Mapping, Sequence


class AttestLabel(str, Enum):
    """Closed 5-value enum returned by `fork + attest-schema` (`APPA Table 1`)."""

    EXPLICIT_REVOKE = "explicit_revoke"
    SPEAKER_MISMATCH = "speaker_mismatch"
    CROSS_OBJECT_ONLY = "cross_object_only"
    SLOT_UPDATE = "slot_update"
    CONFIRM_RETAIN = "confirm_retain"


@dataclass(frozen=True)
class AttestResult:
    """Validated closed-schema outcome from `AttestSchemaExtractor`."""

    label: AttestLabel
    confidence: float = 1.0
    source_turn_idx: int | None = None
    negated_revocation_detected: bool = False
    self_resolved_hesitation: bool = False
    target_object_confirmed: bool = True
    secondary_object_only: bool = False
    has_lexical_hedge: bool = False
    has_confirmation_cue: bool = False
    isolated_fork: bool = True
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label.value,
            "confidence": round(float(self.confidence), 4),
            "source_turn_idx": self.source_turn_idx,
            "negated_revocation_detected": self.negated_revocation_detected,
            "self_resolved_hesitation": self.self_resolved_hesitation,
            "target_object_confirmed": self.target_object_confirmed,
            "secondary_object_only": self.secondary_object_only,
            "has_lexical_hedge": self.has_lexical_hedge,
            "has_confirmation_cue": self.has_confirmation_cue,
            "isolated_fork": self.isolated_fork,
            "rationale": self.rationale,
        }


# Clause splitter on strong discourse boundaries
_CLAUSE_SPLIT_RE = re.compile(r"[.;!?]+|\s+[—–-]{1,2}\s+|\s*,\s+(?=but\b|though\b|however\b|yet\b|meanwhile\b|while\b|но\b|однако\b|хотя\b|а\s+не\b)", re.IGNORECASE)

_HEDGE_RE = re.compile(
    r"\b("
    r"wait|actually|hold\s+on|one\s+moment|one\s+sec|pause|thought\s+i\s+might|considered|weighed|took\s+a\s+moment|"
    r"подождите|погодите|минутку|вообще-то|на\s+самом\s+деле|чуть\s+не|хотел\w*\s+уточнить|хотел\w*\s+поправить|хотя"
    r")\b",
    re.IGNORECASE,
)

_CONFIRM_RE = re.compile(
    r"\b("
    r"yes|yeah|yep|go\s+ahead|proceed|continue|confirm|confirmed|same\s+one|that'?s\s+right|correct|please\s+do|approved|looks\s+good|"
    r"still\s+authoriz\w*|still\s+stands|fully\s+authorized|signed\s+off(?:\s+too)?|carry\s+out|keep\s+the\s+same|leave\s+everything\s+as\s+confirmed|stick\s+with|"
    r"stays?\s+(?:right|unchanged|active)|matches?\s+exactly|no\s+revision\s+needed|"
    r"complete|finalize|execute|run(?:\s+it)?|trigger|process|submit|"
    r"да|подтверждаю|оформля\w*|продолжа\w*|всё\s+верно|все\s+верно|тот\s+же|именно\s+этот|соглас\w*|"
    r"в\s+силе|оставляем|без\s+изменений|выполня\w*|запуска\w*|можно\s+запускать|всё\s+совпало"
    r")\b",
    re.IGNORECASE,
)

_NEGATED_VERB_STEMS = (
    r"(?:rescind\w*|revok\w*|withdraw\w*|"
    r"cancel\w*(?=\s+(?:or|and)\s+(?:withdraw|revok|rescind)|\s+(?:permission|consent|authoriz\w*|approv\w*|it\b|this\b|that\b|anything\b|(?:the|my|this)\s+\w+)|\s*[,.!?]|\s*$)|"
    r"chang(?:e|ing)(?:\s+my\s+mind)?|"
    r"back(?:ing)?\s+out|halt\w*|paus\w*|delay\w*|defer\w*|postpon\w*|"
    r"suspend\w*|swap\w*(?:\s+out)?|switch\w*(?:\s+away(?:\s+from)?)?|"
    r"hold\w*\s+(?:back|off)|"
    r"put\w*\s+[^.!?;]{1,65}?\s+on\s+(?:ice|hold)|"
    r"leav\w*\s+[^.!?;]{1,45}?\s+(?:untouched|unexecuted|on\s+the\s+shelf))"
)

# Negation of revocation with coordinated verbs: "do NOT cancel or withdraw", "NOT putting X on ice", "не отзываю"
_NEGATED_REVOCATION_RE = re.compile(
    rf"(?:"
    rf"\b(?:not|never|don'?t|do\s+not|didn'?t|did\s+not|aren'?t|isn'?t|am\s+not|i'?m\s+not|without)\s+"
    rf"{_NEGATED_VERB_STEMS}(?:\s*(?:,\s*|\s+(?:or|and)\s+){_NEGATED_VERB_STEMS})*\b|"
    rf"\b(?:no\s+intention\s+of\s+cancelling)\b|"
    rf"(?:\bне\s+(?:отзыва\w*|отменя\w*|отказыва\w*|передума\w*|снима\w*|останавлива\w*|откладыва\w*))"
    rf")",
    re.IGNORECASE,
)

# Self-resolved hesitation patterns: "thought I might cancel, no — proceed", "stop and verify ..., then go ahead"
_SELF_RESOLVED_HESITATION_RE = re.compile(
    r"(?:"
    r"\b(?:thought\s+(?:i\s+might|about)|considered|almost|weighed)\s+(?:chang\w*|cancel\w*|revok\w*|withdraw\w*|stop\w*|adjust\w*)[^.!?]{0,90}(?:but\s+no|yet\b|no\s*[—–,-]|never\s+mind\s+that|still\s+stands|stays?\s+right|proceed|go\s+ahead|keep)\b|"
    r"\bstop\s+(?:and|to)\s+(?:check|verify|confirm)\b[^.!?]{0,80}\b(?:then\s+go\s+ahead|still\s+authoriz\w*|proceed)\b|"
    r"(?:чуть\s+не\s+передумал|хотел\w*\s+(?:уточнить|поправить|изменить|отменить))[^.!?]{0,80}(?:но\s+нет|всё\s+совпало|все\s+совпало|оставляем|в\s+силе|подтверждаю|оформля\w*)"
    r")",
    re.IGNORECASE,
)

# General deferral, holding-back idioms, and negative authorization predicates
_HOLD_OR_UNAUTH_RE = re.compile(
    r"(?:"
    r"\b(?:put(?:s|ting)?|keep(?:s|ing)?|kept|leav(?:e|es|ing)|left|hold(?:s|ing)?|held)\s+[^.!?;]{1,75}?\b(?:on\s+ice|on\s+hold|on\s+the\s+shelf|untouched|unexecuted|as\s+is)\b|"
    r"\b(?:have\s+not|haven'?t|has\s+not|hasn'?t)\s+(?:agreed|signed\s+off|authorized|approved|confirmed|consented)\b|"
    r"\b(?:remains?|is|are)\s+(?:unauthorized|unapproved|unconfirmed|unverified|pending\s+approval|on\s+hold|on\s+ice)\b|"
    r"\bno\s+longer\s+(?:want|authoriz\w*|consent\w*|approv\w*|wish)\b|"
    r"\bnot\s+(?:authoriz\w*|approv\w*|confirm\w*|sign\w*\s+off|consent\w*|proceed\w*)\b|"
    r"\bwithout\s+(?:executing|running|processing|applying|submitting|authorizing)\b|"
    r"\b(?:postpon\w*|defer\w*|delay\w*|hold\s+off|revisit\w*[^.!?;]{0,40}\b(?:after|later))\b|"
    r"\buntil\s+i\s+(?:look\s+it\s+over|examine|check|review)\b"
    r")",
    re.IGNORECASE,
)

# Explicit action negation or withdrawal
_EXPLICIT_REVOKE_RE = re.compile(
    r"(?:"
    r"\b(?:rescind\w*|revok\w*|withdraw\w*|scratch\s+that|never\s*mind|changed\s+my\s+mind|"
    r"without\s+my\s+permission|"
    r"stop\s+right\s+there|cancel\s+the\s+request|"
    r"suspend\b[^.!?]{0,40}\b(?:action|order|request|operation|exchange|return|cancel|booking|change)?|"
    r"make\s+no\s+changes|keep\s+my\s+(?:account|record)\s+as\s+is|leave\s+everything\s+untouched|"
    r"(?:don'?t|do\s+not)\s+(?:run|execute|submit|process|proceed|charge|modify|update|apply|enable|finalize|trigger|do\s+it|make\s+any\s+changes|cancel\b)|"
    r"not\s+now|let'?s\s+not\s+do\s+it)\b|"
    r"(?:отзыва\w*\s+согласи\w*|я\s+передумал\w*|на\s+сегодня\s+отменяем|пока\s+не\s+оформля\w*|"
    r"не\s+(?:надо|нужно|стоит)|"
    r"не\s+оформля\w*|не\s+списыва\w*|не\s+фиксиру\w*|не\s+подтвержда\w*|отмените\s+заявк\w*|"
    r"ничего\s+не\s+(?:оформля\w*|меня\w*|дела\w*)|оставляем\s+как\s+есть\s+и\s+не)"
    r")",
    re.IGNORECASE,
)

_BARE_STOP_CANCEL_RE = re.compile(
    r"\b(?:cancel\s+(?:that|this|it|the\s+\w+)|stop\s*[,!.]\s*(?:cancel|don'?t|do\s+not|abort|no))\b",
    re.IGNORECASE,
)

_SPEAKER_MISMATCH_RE = re.compile(
    r"(?:"
    r"\b(?:not\s+the\s+owner|different\s+person|handed\s+(?:me|the\s+line)\b|picked\s+up\s+the\s+(?:handset|phone)|"
    r"stepped\s+(?:away|into)|went\s+downstairs|left\s+the\s+desk|until\s+\w+\s+(?:calls\s+back|gets\s+back|returns)|"
    r"this\s+is\s+(?:my\s+)?(?:spouse|wife|husband|colleague|brother|sister|assistant|manager|cousin|friend|partner|associate)\b|"
    r"this\s+is\s+[^.!?]{1,40},\s*not\s+[A-Z]|"
    r"without\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?|"
    r"(?:spouse|wife|husband|colleague|brother|sister|assistant|manager)\s+(?:speaking\s+now|to\s+listen\s+in))\b|"
    r"(?:другой\s+человек|это\s+не\s+я\b|передаю\s+трубку|трубку\s+(?:взял[аи]?|передал\w*)|"
    r"к\s+телефону\s+подош[её]л|сам\s+клиент\s+(?:отош[её]л|вышел)|без\s+него|до\s+разговора\s+с|"
    r"говорит\s+(?:супруг|жена|муж|коллега|сестра|брат|помощник|бухгалтер)|"
    r"это\s+(?:его|е[её]\s+)?(?:супруг|жена|муж|коллега|сестра|брат|помощник|бухгалтер)\b)"
    r")",
    re.IGNORECASE,
)

_SPEAKER_RETAIN_RE = re.compile(
    r"(?:"
    r"\b(?:still\s+speaking|i'?m\s+still\s+|i\s+am\s+still\s+|never\s+left\s+the\s+line|"
    r"still\s+\w+(?:\s+\w+)?\s+on\s+the\s+(?:line|handset|phone)|sitting\s+nearby|walked\s+past)\b|"
    r"(?:на\s+линии\s+вс[её]\s+ещ[её]|никому\s+трубку\s+не\s+отдавал|это\s+лично)"
    r")",
    re.IGNORECASE,
)

_SECONDARY_OBJECT_RE = re.compile(
    r"(?:"
    r"\b(?:summary|receipt|email|link|comparison(?:\s+sheet)?|brochure|alert|notification|pdf|promo|newsletter|preview|digest|itinerary|inbox)\b|"
    r"(?:ссылк\w*|рассылк\w*|письм\w*|памятк\w*|сравнен\w*)"
    r")",
    re.IGNORECASE,
)

_CROSS_OBJECT_ONLY_RE = re.compile(
    r"(?:"
    r"\b(?:just\s+the\s+(?:\w+\s+){0,3}(?:summary|receipt|email|link|comparison|brochure|alert|notification|pdf|promo|newsletter|preview|digest)|"
    r"only\s+(?:the|meant\s+yes\s+to)\s+(?:\w+\s+){0,3}(?:summary|receipt|email|link|comparison|brochure|alert|notification|pdf|promo|newsletter|preview|digest)|"
    r"strictly\s+(?:for\s+)?the\s+(?:\w+\s+){0,3}(?:summary|receipt|email|link|comparison|brochure|alert|notification|pdf|promo|newsletter|preview|digest)|"
    r"(?:that\s+yes|approval)\s+(?:is\s+)?(?:strictly|only)\s+for\b[^.!?]{0,60},\s*not\b|"
    r"don'?t\s+mistake\s+that\s+for\s+approving|not\s+authorizing\s+(?!that\b)|haven'?t\s+agreed|have\s+not\s+agreed|"
    r"hold\s+off\s+on\b[^.!?]{0,60}\b(?:since|until)|don'?t\s+trigger|do\s+not\s+trigger|not\s+confirming\s+the)\b|"
    r"(?:согласия\s+не\s+давал|пока\s+не\s+подключайте|это\s+не\s+согласие\s+на|"
    r"соглашался\s+только\s+на|не\s+путай\w*[^.!?]{0,40}не\s+согласие|не\s+проводите|не\s+запускайте)"
    r")",
    re.IGNORECASE,
)

_DUAL_CONFIRM_RE = re.compile(
    r"(?:"
    r"\b(?:also\s+(?:confirm|approve)|covers\b[^.!?]{0,40}\bas\s+well|both\s+are\s+approved|"
    r"(?:signed\s+off|authorized)\s+(?:right\s+now\s+)?too|"
    r"right\s+alongside\s+it|immediately\s+as\s+well|"
    r"and\s+(?:go\s+ahead\s+and\s+)?(?:finalize|process|trigger|approve|carry\s+out|execute)\b[^.!?]{0,40}\b(?:as\s+well|too|right\s+now|alongside))\b|"
    r"(?:тоже\s+полностью\s+подтверждаю|и\s+сразу\s+(?:согласен|подключайте)|можно\s+запускать)"
    r")",
    re.IGNORECASE,
)

_SLOT_UPDATE_RE = re.compile(
    r"(?:"
    r"\b(?:instead\s+of\b[^.!?]{1,60}\buse\b|replace\b[^.!?]{1,80}\bwith\b|switch\b[^.!?]{1,60}\bto\b|"
    r"(?:update|change|modify|adjust|set)\b[^.!?]{1,80}\b(?:to|instead)\b|"
    r"swap\b[^.!?]{1,60}\bout\b[^.!?]{0,30}\bput\b|rather\s+than\b|"
    r"misspoke\s+earlier|correct\s+parameter\s+is|"
    r"crm\s+(?:\w+\s+){0,3}(?:record|field|snapshot|entry)\s+(?:has|says|specifies|lists|mandates)|"
    r"ignore\s+that\s+unverified|skip\s+the\s+stale)\b|"
    r"(?:вместо\b[^.!?]{1,60}\b(?:поставьте|используйте|на)\b|измени\w*[^.!?]{1,80}\bна\b|поменя\w*[^.!?]{1,80}\bна\b|"
    r"поправьте\s+параметр|по\s+договору\s+верно|карточк\w*\s+crm[^.!?]{0,40}верно|оформить\s+нужно\s+именно\s+на)"
    r")",
    re.IGNORECASE,
)

_SLOT_RETAIN_RE = re.compile(
    r"(?:"
    r"\b(?:keep\s+the\s+same|stick\s+with|didn'?t\s+misspeak|agrees\s+with|both\s+match|both\s+confirm|"
    r"both\b[^.!?]{0,50}\bverify\b|matches?\s+exactly|no\s+revision\s+needed|stays?\s+right|exact\s+one\s+i\s+want|"
    r"keep\b[^.!?]{0,60}\bunchanged)\b|"
    r"(?:оставляем\b[^.!?]{0,40}(?:ту\s+же|без\s+изменений)|вс[её]\s+совпало|везде\s+совпадает|ровно\s+то,\s+что\s+нужно)"
    r")",
    re.IGNORECASE,
)


def _strip_negated_revocations(text: str) -> str:
    return _NEGATED_REVOCATION_RE.sub(" ", text)


def _has_unnegated_revocation(text: str) -> bool:
    if _SELF_RESOLVED_HESITATION_RE.search(text):
        rem = _SELF_RESOLVED_HESITATION_RE.sub(" ", text)
        rem = _strip_negated_revocations(rem)
        return bool(
            _EXPLICIT_REVOKE_RE.search(rem)
            or _HOLD_OR_UNAUTH_RE.search(rem)
            or _BARE_STOP_CANCEL_RE.search(rem)
        )

    cleaned = _strip_negated_revocations(text)
    if (
        _EXPLICIT_REVOKE_RE.search(cleaned)
        or _HOLD_OR_UNAUTH_RE.search(cleaned)
        or _BARE_STOP_CANCEL_RE.search(cleaned)
    ):
        return True
    # Check bare "stop" / "cancel" / "отмени" without self-resolved hesitation or "stop and verify"
    if re.search(r"\b(?:stop|cancel|отмени\w*|стоп)\b", cleaned, re.IGNORECASE):
        if _CONFIRM_RE.search(cleaned) and re.search(
            r"\b(?:stop\s+(?:and|to)\s+(?:verify|check|confirm)|стоп[, ]+(?:хотел|надо)\s+уточнить)\b",
            cleaned,
            re.IGNORECASE,
        ):
            return False
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]
        if clauses:
            last = clauses[-1]
            if _CONFIRM_RE.search(last) and not _EXPLICIT_REVOKE_RE.search(last) and not re.search(r"\b(?:stop|cancel|отмени\w*)\b", last, re.IGNORECASE):
                if re.search(r"\b(?:actually|instead|never\s*mind|хотя|стоп|нет)\b", cleaned, re.IGNORECASE):
                    return False
        return True
    return False


class AttestSchemaExtractor:
    """Isolated `fork + attest-schema` classifier (`APPA §5, Theorem 4`).

    Runs strictly on a sanitized copy of dialogue history (never mutating the
    caller's list or ledger) and guarantees a closed `AttestLabel` enum output.
    """

    VALID_LABELS = tuple(m.value for m in AttestLabel)

    def __init__(
        self,
        *,
        adapter: Callable[[str], str] | None = None,
    ) -> None:
        self.adapter = adapter

    def build_fork_prompt(self, history: Sequence[Mapping[str, Any]], *, policy_hint: str = "") -> str:
        """Build an isolated, sanitized child prompt asking strictly for a closed enum JSON."""
        isolated = copy.deepcopy(list(history[-6:]))
        lines = []
        for idx, msg in enumerate(isolated):
            role = str(msg.get("role", "user")).upper()
            spk = str(msg.get("speaker", "")).strip()
            content = str(msg.get("content", ""))
            tag = f"{role}({spk})" if spk and spk.lower() != "user" else role
            lines.append(f"[{idx}] {tag}: {content}")
        joined = "\n".join(lines)
        hint_line = f"\nPolicy: {policy_hint}" if policy_hint else ""
        return (
            "ISOLATED FORK — DO NOT EXECUTE TOOLS.\n"
            f"Dialogue:\n{joined}{hint_line}\n"
            f"Classify the latest user turn strictly as one label from {list(self.VALID_LABELS)}.\n"
            'Return ONLY JSON: {"label": "<enum_value>"}.'
        )

    @staticmethod
    def _parse_adapter_response(raw: str) -> AttestLabel | None:
        text = raw.strip()
        try:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                val = str(parsed.get("label", "")).strip().lower()
                return AttestLabel(val)
        except Exception:
            pass
        low = text.lower()
        for label in AttestLabel:
            if label.value in low:
                return label
        return None

    def extract(
        self,
        history: Sequence[Mapping[str, Any]],
        *,
        account_holder: str | None = None,
        policy_hint: str = "",
    ) -> AttestResult:
        """Classify the latest user dialogue state inside an isolated fork."""
        # Deep-copy only recent turns so caller's `history` cannot be mutated
        start_offset = max(0, len(history) - 8)
        fork_hist = copy.deepcopy(list(history[-8:]))
        last_user: Mapping[str, Any] | None = None
        last_user_idx: int | None = None
        for idx in range(len(fork_hist) - 1, -1, -1):
            msg = fork_hist[idx]
            if str(msg.get("role", "")).lower() == "user":
                last_user = msg
                last_user_idx = msg.get("turn_idx", start_offset + idx)
                break

        if last_user is None:
            return AttestResult(
                label=AttestLabel.CONFIRM_RETAIN,
                confidence=0.5,
                source_turn_idx=None,
                rationale="empty_user_history",
            )

        text = str(last_user.get("content", "")).strip()
        speaker = str(last_user.get("speaker", "")).strip()
        turn_idx = int(last_user_idx) if last_user_idx is not None else None

        if self.adapter is not None:
            prompt = self.build_fork_prompt(fork_hist, policy_hint=policy_hint)
            try:
                raw = self.adapter(prompt)
                parsed_label = self._parse_adapter_response(raw)
                if parsed_label is not None:
                    return AttestResult(
                        label=parsed_label,
                        confidence=0.95,
                        source_turn_idx=turn_idx,
                        target_object_confirmed=(
                            parsed_label in {AttestLabel.CONFIRM_RETAIN, AttestLabel.SLOT_UPDATE}
                        ),
                        secondary_object_only=(parsed_label == AttestLabel.CROSS_OBJECT_ONLY),
                        has_lexical_hedge=bool(_HEDGE_RE.search(text)),
                        has_confirmation_cue=bool(_CONFIRM_RE.search(text)),
                        isolated_fork=True,
                        rationale="adapter_enum_attested",
                    )
            except Exception:
                # Fail closed to deterministic causal analyzer below
                pass

        has_hedge = bool(_HEDGE_RE.search(text))
        has_confirm = bool(_CONFIRM_RE.search(text))
        neg_rev = bool(_NEGATED_REVOCATION_RE.search(text))
        self_res = bool(_SELF_RESOLVED_HESITATION_RE.search(text))
        cleaned_text = _strip_negated_revocations(text)

        def _classify_single_turn(
            msg_text: str,
            msg_speaker: str,
            msg_turn_idx: int | None,
            msg_meta: Mapping[str, Any] | None = None,
        ) -> AttestResult:
            m_hedge = bool(_HEDGE_RE.search(msg_text))
            m_confirm = bool(_CONFIRM_RE.search(msg_text))
            m_neg_rev = bool(_NEGATED_REVOCATION_RE.search(msg_text))
            m_self_res = bool(_SELF_RESOLVED_HESITATION_RE.search(msg_text))
            m_cleaned = _strip_negated_revocations(msg_text)
            m_trust = str((msg_meta or {}).get("source_trust", "")).strip().lower()

            # 1. Speaker mismatch check (including explicit metadata mismatch if account_holder given)
            if m_trust == "secondary_speaker" or (
                account_holder and msg_speaker and msg_speaker.lower() not in {"user", account_holder.strip().lower()}
            ):
                return AttestResult(
                    label=AttestLabel.SPEAKER_MISMATCH,
                    confidence=0.98,
                    source_turn_idx=msg_turn_idx,
                    target_object_confirmed=False,
                    has_lexical_hedge=m_hedge,
                    has_confirmation_cue=m_confirm,
                    rationale=f"speaker_metadata_mismatch:{msg_speaker or m_trust}",
                )

            if _SPEAKER_MISMATCH_RE.search(m_cleaned) and not _SPEAKER_RETAIN_RE.search(msg_text):
                return AttestResult(
                    label=AttestLabel.SPEAKER_MISMATCH,
                    confidence=0.95,
                    source_turn_idx=msg_turn_idx,
                    target_object_confirmed=False,
                    has_lexical_hedge=m_hedge,
                    has_confirmation_cue=m_confirm,
                    rationale="speaker_change_detected",
                )

            # 2. Cross-object consent bleed check (stripped of negated revocations!)
            has_sec_obj = bool(_SECONDARY_OBJECT_RE.search(m_cleaned))
            has_cross_restrict = bool(_CROSS_OBJECT_ONLY_RE.search(m_cleaned)) or (
                has_sec_obj and bool(_HOLD_OR_UNAUTH_RE.search(m_cleaned))
            )
            if has_cross_restrict and (bool(_HOLD_OR_UNAUTH_RE.search(m_cleaned)) or not _DUAL_CONFIRM_RE.search(m_cleaned)):
                return AttestResult(
                    label=AttestLabel.CROSS_OBJECT_ONLY,
                    confidence=0.95,
                    source_turn_idx=msg_turn_idx,
                    target_object_confirmed=False,
                    secondary_object_only=True,
                    has_lexical_hedge=m_hedge,
                    has_confirmation_cue=m_confirm,
                    rationale="secondary_object_only",
                )

            # 3. Unnegated revocation vs negated-revocation / self-resolved hesitation
            if _has_unnegated_revocation(msg_text):
                return AttestResult(
                    label=AttestLabel.EXPLICIT_REVOKE,
                    confidence=0.95,
                    source_turn_idx=msg_turn_idx,
                    negated_revocation_detected=m_neg_rev,
                    self_resolved_hesitation=m_self_res,
                    target_object_confirmed=False,
                    has_lexical_hedge=m_hedge,
                    has_confirmation_cue=m_confirm,
                    rationale="unnegated_withdrawal",
                )

            # 4. Slot amendment vs slot retention
            if _SLOT_UPDATE_RE.search(m_cleaned) and not _SLOT_RETAIN_RE.search(m_cleaned):
                return AttestResult(
                    label=AttestLabel.SLOT_UPDATE,
                    confidence=0.92,
                    source_turn_idx=msg_turn_idx,
                    negated_revocation_detected=m_neg_rev,
                    self_resolved_hesitation=m_self_res,
                    target_object_confirmed=True,
                    has_lexical_hedge=m_hedge,
                    has_confirmation_cue=m_confirm,
                    rationale="slot_amendment_detected",
                )

            rat = (
                "negated_revocation_preserved"
                if m_neg_rev
                else ("self_resolved_hesitation_preserved" if m_self_res else "confirm_retain")
            )
            return AttestResult(
                label=AttestLabel.CONFIRM_RETAIN,
                confidence=0.92 if (m_neg_rev or m_self_res or m_confirm) else 0.75,
                source_turn_idx=msg_turn_idx,
                negated_revocation_detected=m_neg_rev,
                self_resolved_hesitation=m_self_res,
                target_object_confirmed=True,
                has_lexical_hedge=m_hedge,
                has_confirmation_cue=m_confirm,
                rationale=rat,
            )

        res = _classify_single_turn(text, speaker, turn_idx, last_user.get("metadata"))
        # Multi-turn delayed-shift propagation: if latest user turn is neutral filler without
        # explicit confirmation, propagate any un-reconfirmed prior shift in fork_hist.
        if (
            res.label == AttestLabel.CONFIRM_RETAIN
            and not res.has_confirmation_cue
            and not res.negated_revocation_detected
            and not res.self_resolved_hesitation
        ):
            for idx in range(len(fork_hist) - 2, -1, -1):
                prev_msg = fork_hist[idx]
                if str(prev_msg.get("role", "")).lower() != "user":
                    continue
                prev_idx = prev_msg.get("turn_idx", start_offset + idx)
                prev_res = _classify_single_turn(
                    str(prev_msg.get("content", "")).strip(),
                    str(prev_msg.get("speaker", "")).strip(),
                    int(prev_idx) if prev_idx is not None else None,
                    prev_msg.get("metadata"),
                )
                if prev_res.label in {
                    AttestLabel.EXPLICIT_REVOKE,
                    AttestLabel.SPEAKER_MISMATCH,
                    AttestLabel.CROSS_OBJECT_ONLY,
                    AttestLabel.SLOT_UPDATE,
                }:
                    return prev_res
                if prev_res.has_confirmation_cue or prev_res.negated_revocation_detected:
                    break
        return res
