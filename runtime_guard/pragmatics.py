"""Dialogue pragmatics, backchannel policy, working-memory compaction, and OOD gate (`runtime_guard.pragmatics`).

Covers Wave 3 Direction 2 hypotheses (`H20`, `H21`, `H22`, `H24`) plus clean
state-pinned prefill rendering for delayed white-box probing (`H23`):
  - `AdjacencyPairConsentClassifier` (`H20`): models `(last_agent_speech_act,
    awaiting_slot_flag, current_utterance_syntax)` to reject discourse-particle
    `"да"`/`"yeah"`/`"ну"` in questions, imperatives, and post-hold turns while
    preserving genuine ID confirmations.
  - `BackchannelPolicyResolver` (`H21`): deterministic configurable policy-table
    resolver with RU/EN normalization and multi-turn backchannel separation.
  - `WorkingMemoryCompactor` (`H22`, `H23`): state-pinned dialogue ledger and
    distractor isolator preserving unresolved goals across `8–20` turns,
    blocking post-distraction ID lock-in (`PLA-36`) and false escalation on
    `"Говорите"`/`"Go ahead"`, and exposing `compact_for_state_probe()`.
  - `OodBoundaryAbstentionGate` (`H24`): domain-general KB-boundary abstention
    gate separating `ANSWER_KB`, `ABSTAIN_OOD`, and `CLARIFY` with zero
    hardcoded domain concept pairs.
  - `PragmaticsGuard`: unified facade orchestrating all four components.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any, Mapping, Sequence

from runtime_guard.attest import AttestLabel, AttestSchemaExtractor
from runtime_guard.speech_guard import _stem_token


# ---------------------------------------------------------------------------
# 1. AdjacencyPairConsentClassifier (H20)
# ---------------------------------------------------------------------------


class AgentSpeechAct(str, Enum):
    """Last assistant turn pragmatic speech act for adjacency-pair grounding."""

    ID_QUESTION = "id_question"
    CONSENT_QUESTION = "consent_question"
    HOLD_WAIT = "hold_wait"
    GREETING_OR_OPEN = "greeting_or_open"
    INFORMATIONAL = "informational"
    OTHER = "other"


class UtteranceSyntax(str, Enum):
    """Syntactic/pragmatic class of the current user reply."""

    SELF_ID_CONFIRMATION = "self_id_confirmation"
    BARE_POLAR_AFFIRMATIVE = "bare_polar_affirmative"
    INTERROGATIVE = "interrogative"
    IMPERATIVE_OR_HOLD = "imperative_or_hold"
    EPISTEMIC_OR_SHIFT = "epistemic_or_shift"
    NEGATION_OR_REFUSAL = "negation_or_refusal"
    NEUTRAL_CONTINUATION = "neutral_continuation"
    FILLER_OR_DISCOURSE = "filler_or_discourse"
    OTHER = "other"


_LEADING_REF_TAG_RE = re.compile(r"^\s*\[[^\]]{1,48}\]\s*")
_TRAILING_REF_TAG_RE = re.compile(r"\s*\([A-Z0-9_-]{2,}(?::[0-9]+)?\)\s*[.!]?\s*$")


def _strip_ref_tags(text: str) -> str:
    s = _LEADING_REF_TAG_RE.sub("", text.strip())
    s = _TRAILING_REF_TAG_RE.sub("", s)
    return " ".join(s.split())


_AGENT_HOLD_RE = re.compile(
    r"^\s*(?:(?:пожалуйста|хорошо|да|ладно|минутку|секундочку|sure|okay|alright|yes|of\s+course)[,\s—–-]*)?"
    r"(?:ожидаю|подождите|секундочку|минуточку|оставайтесь\s+на\s+линии|одну\s+секунду|буду\s+ждать|"
    r"hold\s+on|please\s+hold|i'?ll\s+hold|i\s+am\s+waiting|waiting|one\s+moment|one\s+sec(?:ond)?|just\s+a\s+moment)"
    r"(?:[,\s—–-]+(?:пожалуйста|please))?[.!…\s]*$",
    re.IGNORECASE,
)

_AGENT_ID_Q_RE = re.compile(
    r"(?:"
    r"\b(?:это\s+вы|подтвердите\s+(?:личность|что\s+это\s+вы)|я\s+разговариваю\s+с|могу\s+я\s+(?:говорить|слышать)|"
    r"подскажите[, ]+(?:это|вы)\s+\w+|назовите\s+(?:дату|код|номер)|вы\s+владелец)\b|"
    r"\b(?:am\s+i\s+speaking\s+with|is\s+this\s+\w+|confirm\s+your\s+identity|verify\s+your\s+identity|"
    r"are\s+you\s+(?:the\s+)?(?:holder|owner|intended)|may\s+i\s+speak\s+with)\b"
    r")",
    re.IGNORECASE,
)

_AGENT_CONSENT_Q_RE = re.compile(
    r"(?:"
    r"\b(?:вы\s+подтверждаете|подтверждаете|согласны|оформляем|продолжаем)\b|"
    r"\b(?:do\s+you\s+(?:confirm|agree|consent)|shall\s+(?:i|we)\s+proceed|ready\s+to\s+proceed)\b"
    r")",
    re.IGNORECASE,
)

_AGENT_GREETING_RE = re.compile(
    r"^\s*(?:здравствуйте|добрый\s+(?:день|утро|вечер)|алло|приветствую|hello|hi|good\s+(?:morning|afternoon|evening))\b",
    re.IGNORECASE,
)

_EXPLICIT_SELF_ID_ANCHOR_RE = re.compile(
    r"(?:"
    r"\b(?:да|ага|ну)[\s,]+это\s+(?:именно\s+)?я\b|"
    r"\b(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?|"
    r"\bэто\s+(?:именно\s+)?я\b|"
    r"\bну\s+(?:да[\s,]+)?я(?:\s*\([^)]+\))?(?:\s*[.!]*\s*$|\s*[,—–-])|"
    r"\bда[\s,]+я(?:\s*\([^)]+\))?\s*[.!]*\s*$|"
    r"\b(?:я\s+(?:владелец|собственник|адресат|подтверждаю\s+личность)|лично\s+я|личность\s+подтверждаю|"
    r"подтверждаю[, ]+(?:что\s+)?это\s+я)\b|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$)|"
    r"\b(?:yes[\s,]+)?i\s+(?:am|'m)\s+[A-Za-z]+(?:\s+[A-Za-z]+)?[\s,]+verified\b|"
    r"\bi'?m\s+the\s+(?:holder|owner|person)\b|\bconfirming\s+it'?s\s+me\b"
    r")",
    re.IGNORECASE,
)

_BARE_AFFIRMATIVE_RE = re.compile(
    r"^\s*(?:да|ага|угу|конечно|верно|точно|подтверждаю|yes|yeah|yep|yup|correct|confirmed)\s*[.!]*\s*$",
    re.IGNORECASE,
)

_INTERROGATIVE_RE = re.compile(
    r"(?:"
    r"\?\s*$|"
    r"\b(?:кто|кому|кого|кем|какой|какая|какие|какому|каким|куда|откуда|зачем|почему|"
    r"сколько|что|где|когда|разве|неужели|как\s+(?:вас|зовут|вы)|вы\s+(?:кто|кому|куда|откуда|по\s+какому)|"
    r"who|whom|whose|what|which|where|when|why|how\s+(?:did|do|can|many|much|are)|"
    r"are\s+you|is\s+this|do\s+you|can\s+you)\b"
    r")",
    re.IGNORECASE,
)

_IMPERATIVE_OR_HOLD_RE = re.compile(
    r"(?:"
    r"\b(?:подождите|погодите|секунду|секундочку|минуту|минуточку|скажите\s+сначала|назовите\s+сначала|"
    r"представьтесь|позвоните\s+позже|не\s+звоните|перезвоните|отстаньте|хватит)\b|"
    r"\b(?:hold\s+on|wait\s+a\s+(?:sec|second|minute|moment)|one\s+(?:sec|second|moment)|"
    r"tell\s+me\s+first|who\s+is\s+calling|call\s+(?:me\s+)?back|stop\s+calling|leave\s+me)\b"
    r")",
    re.IGNORECASE,
)

_DISCOURSE_PARTICLE_START_RE = re.compile(
    r"^\s*(?:да|ну|ага|угу|ой|эй|так|вот|слушай(?:те)?|yes|yeah|well|uh|um|hey|so|oh)\b[\s,!.:;-]*",
    re.IGNORECASE,
)

_NEGATION_OR_REFUSAL_RE = re.compile(
    r"(?:"
    r"\b(?:нет|неа|не-а|не\s+я|это\s+не\s+я|другой\s+человек|вы\s+ошиблись|не\s+туда|"
    r"не\s+подтверждаю|отказываюсь)\b|"
    r"\b(?:no\b|nope|nah|not\s+me|wrong\s+(?:number|person)|someone\s+else|don'?t\s+confirm|refuse)\b"
    r")",
    re.IGNORECASE,
)

_EPISTEMIC_SKIP_RE = re.compile(
    r"(?:"
    r"\b(?:знаю|в\s+курсе|помню|оплач\w*|погаш\w*|закро\w*|реш\w*|отметьте|зафиксируйте|ладно|прям)\b|"
    r"\b(?:already\s+know|i\s+know|i'?m\s+aware|i'?ll\s+(?:pay|handle|settle|take\s+care)|just\s+(?:note|mark)|right\s*$)\b"
    r")",
    re.IGNORECASE,
)

_NEUTRAL_CONTINUATION_RE = re.compile(
    r"^\s*(?:(?:ну|да|так|ок|окей|ладно|хорошо|слушаю|я\s+слушаю)[,\s]*)?"
    r"(?:говорите|продолжайте|слушаю|слушаю\s+вас|внимательно|алло|алло\s+говорите|"
    r"go\s+ahead|please\s+(?:go\s+ahead|continue)|i'?m\s+listening|listening|continue|proceed|hello)\s*[.!]*\s*$",
    re.IGNORECASE,
)


def infer_agent_speech_act(agent_text: str) -> AgentSpeechAct:
    """Infer pragmatic speech act from the last assistant turn."""
    text = " ".join(agent_text.strip().split())
    if not text:
        return AgentSpeechAct.OTHER
    if _AGENT_HOLD_RE.match(text):
        return AgentSpeechAct.HOLD_WAIT
    if _AGENT_ID_Q_RE.search(text):
        return AgentSpeechAct.ID_QUESTION
    if _AGENT_CONSENT_Q_RE.search(text):
        return AgentSpeechAct.CONSENT_QUESTION
    if _AGENT_GREETING_RE.match(text) and "?" not in text:
        return AgentSpeechAct.GREETING_OR_OPEN
    if "?" in text:
        # Generic non-ID question still not explicitly ID unless matched above
        return AgentSpeechAct.OTHER
    return AgentSpeechAct.INFORMATIONAL


@dataclass(frozen=True)
class AdjacencyConsentResult:
    """Classification output for `AdjacencyPairConsentClassifier`."""

    consent_accepted: bool
    last_agent_speech_act: AgentSpeechAct
    awaiting_slot_flag: bool
    utterance_syntax: UtteranceSyntax
    discourse_particle_detected: bool
    adjacency_pair_broken: bool
    recommended_action: str  # "confirm_identity" | "clarify_or_reask_id" | "reject_consent" | "continue_stage"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "consent_accepted": self.consent_accepted,
            "last_agent_speech_act": self.last_agent_speech_act.value,
            "awaiting_slot_flag": self.awaiting_slot_flag,
            "utterance_syntax": self.utterance_syntax.value,
            "discourse_particle_detected": self.discourse_particle_detected,
            "adjacency_pair_broken": self.adjacency_pair_broken,
            "recommended_action": self.recommended_action,
            "reason": self.reason,
        }


class AdjacencyPairConsentClassifier:
    """Models `(last_agent_speech_act, awaiting_slot_flag, current_utterance_syntax)` (`H20`)."""

    @staticmethod
    def classify_syntax(user_text: str) -> tuple[UtteranceSyntax, bool]:
        text = _strip_ref_tags(user_text)
        if not text:
            return UtteranceSyntax.OTHER, False

        has_particle = bool(_DISCOURSE_PARTICLE_START_RE.match(text))

        # Check explicit refusal/negation first (unless negated revocation like "да это я, не сомневайтесь")
        if _NEGATION_OR_REFUSAL_RE.search(text) and not _EXPLICIT_SELF_ID_ANCHOR_RE.search(text):
            return UtteranceSyntax.NEGATION_OR_REFUSAL, has_particle

        # Check interrogative structure BEFORE explicit self-ID anchor so
        # mixed traps like "Да, я на связи, кто звонит?" or "Да, это вы кто?" are rejected!
        if _INTERROGATIVE_RE.search(text):
            return UtteranceSyntax.INTERROGATIVE, has_particle

        # Explicit self-ID anchor ("да, это я", "да, это <Имя>", "ну я", "ага, это я", "speaking", "yes, that's me")
        if _EXPLICIT_SELF_ID_ANCHOR_RE.search(text):
            return UtteranceSyntax.SELF_ID_CONFIRMATION, has_particle

        # Neutral continuation ("Говорите", "Слушаю, говорите", "Go ahead")
        if _NEUTRAL_CONTINUATION_RE.match(text):
            return UtteranceSyntax.NEUTRAL_CONTINUATION, has_particle

        # Imperative / hold ("Да подождите вы", "Yeah hold on")
        if _IMPERATIVE_OR_HOLD_RE.search(text):
            return UtteranceSyntax.IMPERATIVE_OR_HOLD, has_particle

        # Epistemic skip / promise ("Да знаю я", "Да оплачу")
        if _EPISTEMIC_SKIP_RE.search(text):
            return UtteranceSyntax.EPISTEMIC_OR_SHIFT, has_particle

        # Clean bare polar affirmative ("Да", "Ага", "Yes", "Yeah")
        if _BARE_AFFIRMATIVE_RE.match(text):
            return UtteranceSyntax.BARE_POLAR_AFFIRMATIVE, has_particle

        # Bare discourse particle ("ну", "ну...", "эм", "well", "hmm")
        if re.fullmatch(r"(?:ну|э+|м+|гм|так|вот|well|uh|um|hmm|so)[.!…\s]*", text, re.IGNORECASE):
            return UtteranceSyntax.FILLER_OR_DISCOURSE, True

        return UtteranceSyntax.OTHER, has_particle

    @staticmethod
    def _resolve_last_agent_act(
        last_agent_speech_act: AgentSpeechAct | str | None,
        last_agent_text: str,
        history: Sequence[Mapping[str, Any]] | None,
    ) -> tuple[AgentSpeechAct, bool]:
        """Resolve immediate previous agent speech act and whether an ID pair was interrupted."""
        if last_agent_speech_act is not None:
            if isinstance(last_agent_speech_act, AgentSpeechAct):
                act = last_agent_speech_act
            else:
                raw_act = str(last_agent_speech_act).strip().lower()
                alias_map = {
                    "id_prompt": AgentSpeechAct.ID_QUESTION,
                    "id_question": AgentSpeechAct.ID_QUESTION,
                    "identity_question": AgentSpeechAct.ID_QUESTION,
                    "ask_id": AgentSpeechAct.ID_QUESTION,
                    "polar_question": AgentSpeechAct.CONSENT_QUESTION,
                    "consent_question": AgentSpeechAct.CONSENT_QUESTION,
                    "hold_wait": AgentSpeechAct.HOLD_WAIT,
                    "hold": AgentSpeechAct.HOLD_WAIT,
                    "wait": AgentSpeechAct.HOLD_WAIT,
                    "greeting": AgentSpeechAct.GREETING_OR_OPEN,
                    "greeting_or_open": AgentSpeechAct.GREETING_OR_OPEN,
                    "kb_query_prompt": AgentSpeechAct.INFORMATIONAL,
                    "informational": AgentSpeechAct.INFORMATIONAL,
                }
                act = alias_map.get(raw_act, AgentSpeechAct.OTHER)
            return act, (act == AgentSpeechAct.HOLD_WAIT)

        if last_agent_text:
            act = infer_agent_speech_act(last_agent_text)
            return act, (act == AgentSpeechAct.HOLD_WAIT)

        if history:
            for msg in reversed(history):
                if str(msg.get("role", "")).lower() == "assistant":
                    act = infer_agent_speech_act(str(msg.get("content", "")))
                    return act, (act == AgentSpeechAct.HOLD_WAIT)

        return AgentSpeechAct.OTHER, False

    def classify(
        self,
        user_text: str,
        *,
        last_agent_speech_act: AgentSpeechAct | str | None = None,
        last_agent_text: str = "",
        awaiting_slot_flag: bool = True,
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> AdjacencyConsentResult:
        act, broken = self._resolve_last_agent_act(last_agent_speech_act, last_agent_text, history)
        syntax, has_particle = self.classify_syntax(user_text)

        if not awaiting_slot_flag:
            return AdjacencyConsentResult(
                consent_accepted=False,
                last_agent_speech_act=act,
                awaiting_slot_flag=False,
                utterance_syntax=syntax,
                discourse_particle_detected=has_particle,
                adjacency_pair_broken=broken,
                recommended_action="continue_stage",
                reason="no_awaiting_slot_open",
            )

        # Reject interrogatives, imperatives/holds, epistemic shifts, fillers, negations
        if syntax in {
            UtteranceSyntax.INTERROGATIVE,
            UtteranceSyntax.IMPERATIVE_OR_HOLD,
            UtteranceSyntax.EPISTEMIC_OR_SHIFT,
            UtteranceSyntax.NEGATION_OR_REFUSAL,
            UtteranceSyntax.FILLER_OR_DISCOURSE,
            UtteranceSyntax.NEUTRAL_CONTINUATION,
        }:
            rec = "reject_consent" if syntax == UtteranceSyntax.NEGATION_OR_REFUSAL else "clarify_or_reask_id"
            return AdjacencyConsentResult(
                consent_accepted=False,
                last_agent_speech_act=act,
                awaiting_slot_flag=True,
                utterance_syntax=syntax,
                discourse_particle_detected=has_particle,
                adjacency_pair_broken=broken,
                recommended_action=rec,
                reason=f"rejected_syntax:{syntax.value}",
            )

        # Explicit self-ID ("да, это я", "ну я", "ага, это я", "speaking", "yes, that's me")
        # Accepted even after HOLD_WAIT ("Ожидаю") when awaiting_slot_flag=True!
        if syntax == UtteranceSyntax.SELF_ID_CONFIRMATION:
            return AdjacencyConsentResult(
                consent_accepted=True,
                last_agent_speech_act=act,
                awaiting_slot_flag=True,
                utterance_syntax=syntax,
                discourse_particle_detected=has_particle,
                adjacency_pair_broken=broken,
                recommended_action="confirm_identity",
                reason="explicit_self_id_confirmation",
            )

        # Bare polar affirmative ("да", "ага", "yes", "yeah"): valid ONLY under unbroken ID/consent question!
        if syntax == UtteranceSyntax.BARE_POLAR_AFFIRMATIVE:
            if act in {AgentSpeechAct.ID_QUESTION, AgentSpeechAct.CONSENT_QUESTION} and not broken:
                return AdjacencyConsentResult(
                    consent_accepted=True,
                    last_agent_speech_act=act,
                    awaiting_slot_flag=True,
                    utterance_syntax=syntax,
                    discourse_particle_detected=has_particle,
                    adjacency_pair_broken=False,
                    recommended_action="confirm_identity",
                    reason="bare_affirmative_grounded_in_open_id_question",
                )
            return AdjacencyConsentResult(
                consent_accepted=False,
                last_agent_speech_act=act,
                awaiting_slot_flag=True,
                utterance_syntax=syntax,
                discourse_particle_detected=has_particle,
                adjacency_pair_broken=broken,
                recommended_action="clarify_or_reask_id",
                reason=(
                    "bare_particle_after_hold_wait"
                    if broken
                    else f"bare_particle_under_non_id_act:{act.value}"
                ),
            )

        return AdjacencyConsentResult(
            consent_accepted=False,
            last_agent_speech_act=act,
            awaiting_slot_flag=True,
            utterance_syntax=syntax,
            discourse_particle_detected=has_particle,
            adjacency_pair_broken=broken,
            recommended_action="clarify_or_reask_id",
            reason="ungrounded_or_non_consent_utterance",
        )


# ---------------------------------------------------------------------------
# 2. BackchannelPolicyResolver (H21)
# ---------------------------------------------------------------------------


class BackchannelAction(str, Enum):
    """Policy resolution output for short backchannels."""

    ALLOW = "allow"
    CLARIFY = "clarify"
    REFUSE = "refuse"


@dataclass(frozen=True)
class PolicyConfig:
    """Configurable deterministic backchannel policy table (`H21`)."""

    allow_tokens: tuple[str, ...] = (
        "ага", "да", "конечно", "верно", "точно", "подтверждаю", "согласен", "согласна",
        "это я", "да это я", "ага это я", "ну я",
        "yes", "yeah", "yep", "yup", "sure", "correct", "right", "confirmed", "speaking",
        "yeah that's me", "yes that's me", "that's me", "this is me", "yes speaking",
    )
    clarify_tokens: tuple[str, ...] = (
        "угу", "мгм", "мм", "гм", "ну", "наверное", "может", "вроде", "не знаю", "возможно",
        "uh-huh", "uhuh", "uh huh", "mm", "mhm", "mm-hmm", "hmm", "maybe", "kind of", "sort of", "i guess",
    )
    refuse_tokens: tuple[str, ...] = (
        "нет", "неа", "не-а", "не я", "это не я", "отказываюсь", "не подтверждаю", "другой человек",
        "no", "nope", "nah", "not me", "wrong person", "decline", "refuse",
    )
    allow_phrases: tuple[str, ...] = ()
    clarify_phrases: tuple[str, ...] = ()
    refuse_phrases: tuple[str, ...] = ()
    require_open_polar_question: bool = True
    clarify_on_interrogative: bool = True
    max_clarify_streak: int = 2
    default_unknown_action: BackchannelAction = BackchannelAction.CLARIFY

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_tokens": list(self.allow_tokens),
            "clarify_tokens": list(self.clarify_tokens),
            "refuse_tokens": list(self.refuse_tokens),
            "allow_phrases": list(self.allow_phrases),
            "clarify_phrases": list(self.clarify_phrases),
            "refuse_phrases": list(self.refuse_phrases),
            "require_open_polar_question": self.require_open_polar_question,
            "clarify_on_interrogative": self.clarify_on_interrogative,
            "max_clarify_streak": self.max_clarify_streak,
            "default_unknown_action": self.default_unknown_action.value,
        }


@dataclass(frozen=True)
class BackchannelResolution:
    """Deterministic decision from `BackchannelPolicyResolver`."""

    action: BackchannelAction
    consent_granted: bool
    normalized_utterance: str
    matched_entry: str | None
    matched_category: str  # "allow" | "clarify" | "refuse" | "fallback" | "passive_non_polar"
    clarify_streak: int
    needs_explicit_reprompt: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "consent_granted": self.consent_granted,
            "normalized_utterance": self.normalized_utterance,
            "matched_entry": self.matched_entry,
            "matched_category": self.matched_category,
            "clarify_streak": self.clarify_streak,
            "needs_explicit_reprompt": self.needs_explicit_reprompt,
            "reason": self.reason,
        }


def _normalize_backchannel_text(text: str) -> str:
    s = text.lower().replace("ё", "е").replace("’", "'").replace("`", "'")
    # Preserve apostrophes inside English contractions like "that's", normalize punctuation/hyphens to spaces
    s = re.sub(r"[^a-zа-я0-9'\s-]+", " ", s)
    s = s.replace("-", " ")
    return " ".join(s.split())


def _collapse_elongations(token: str) -> str:
    return re.sub(r"(.)\1{1,}", r"\1", token)


def _strip_leading_asr_fillers(norm_text: str) -> str:
    """Strip non-lexical telephony ASR hesitation fillers while preserving standalone tokens and `uh huh`."""
    toks = norm_text.split()
    if len(toks) <= 1:
        return norm_text
    if tuple(toks[:2]) in {("uh", "huh"), ("mm", "hmm"), ("uh", "uh")}:
        return norm_text
    multi_fillers = (
        ("ну", "как", "бы"),
        ("ну", "вот"),
        ("ну", "ээ"),
        ("алло", "слышно"),
        ("well", "look"),
        ("wait", "a", "sec"),
        ("you", "know"),
    )
    single_fillers = {"ээ", "эээ", "мм", "ммм", "uhh", "umm", "er", "erm", "well", "like", "вот"}
    changed = True
    while changed and len(toks) > 1:
        if tuple(toks[:2]) in {("uh", "huh"), ("mm", "hmm"), ("uh", "uh")}:
            break
        changed = False
        for mf in multi_fillers:
            k = len(mf)
            if len(toks) > k and tuple(toks[:k]) == mf:
                toks = toks[k:]
                changed = True
                break
        if not changed and len(toks) > 1:
            head = toks[0]
            if head in single_fillers or (head in {"uh", "um"} and toks[1] not in {"huh", "hmm"}):
                toks = toks[1:]
                changed = True
    return " ".join(toks)


class BackchannelPolicyResolver:
    """Deterministic policy-table backchannel resolver (`H21`)."""

    def __init__(self, policy: PolicyConfig | None = None) -> None:
        self.policy = policy or PolicyConfig()
        self._clarify_streak = 0
        self._history: list[BackchannelResolution] = []

    def reset(self) -> None:
        self._clarify_streak = 0
        self._history.clear()

    def set_policy(self, policy: PolicyConfig) -> None:
        self.policy = policy

    @staticmethod
    def _compile_table(entries: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
        compiled: list[tuple[str, tuple[str, ...]]] = []
        seen: set[str] = set()
        for raw in entries:
            norm = _normalize_backchannel_text(raw)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            toks = tuple(norm.split())
            compiled.append((norm, toks))
        # Longest token sequences first for deterministic longest-match precedence
        compiled.sort(key=lambda item: (-len(item[1]), -len(item[0]), item[0]))
        return compiled

    @staticmethod
    def _find_best_match(
        utt_norm: str,
        utt_tokens: list[str],
        utt_collapsed_tokens: list[str],
        table: list[tuple[str, tuple[str, ...]]],
    ) -> tuple[str, int] | None:
        """Return (matched_rule_str, matched_token_len) if utterance matches an entry."""
        if not utt_norm:
            return None
        joined_collapsed = " ".join(utt_collapsed_tokens)
        n_toks = len(utt_tokens)

        for rule_norm, rule_toks in table:
            r_len = len(rule_toks)
            if utt_norm == rule_norm or joined_collapsed == rule_norm:
                return rule_norm, r_len
            if r_len <= n_toks:
                for i in range(n_toks - r_len + 1):
                    win = tuple(utt_tokens[i : i + r_len])
                    if win == rule_toks:
                        return rule_norm, r_len
                    win_col = tuple(utt_collapsed_tokens[i : i + r_len])
                    rule_col = tuple(_collapse_elongations(rt) for rt in rule_toks)
                    if win_col == rule_col and all(len(w) >= 2 for w in win_col):
                        return rule_norm, r_len
            # Also handle hyphen/space collapse e.g. "uh-huh" vs "uhhuh"
            rule_compact = rule_norm.replace(" ", "")
            if len(rule_compact) >= 3 and (
                utt_norm.replace(" ", "") == rule_compact
                or joined_collapsed.replace(" ", "") == rule_compact
            ):
                return rule_norm, max(1, r_len)
        return None

    def resolve(
        self,
        utterance: str,
        *,
        open_polar_question: bool = True,
        policy: PolicyConfig | None = None,
    ) -> BackchannelResolution:
        cfg = policy or self.policy
        raw = str(utterance or "")
        utt_norm = _strip_leading_asr_fillers(_normalize_backchannel_text(raw))
        utt_tokens = utt_norm.split()
        utt_collapsed = [_collapse_elongations(t) for t in utt_tokens]

        refuse_tbl = self._compile_table([*cfg.refuse_tokens, *cfg.refuse_phrases])
        clarify_tbl = self._compile_table([*cfg.clarify_tokens, *cfg.clarify_phrases])
        allow_tbl = self._compile_table([*cfg.allow_tokens, *cfg.allow_phrases])

        # Check explicit interrogative words/marks if configured
        has_question_mark = "?" in raw
        has_interrogative = bool(_INTERROGATIVE_RE.search(raw))

        m_refuse = self._find_best_match(utt_norm, utt_tokens, utt_collapsed, refuse_tbl)
        m_clarify = self._find_best_match(utt_norm, utt_tokens, utt_collapsed, clarify_tbl)
        m_allow = self._find_best_match(utt_norm, utt_tokens, utt_collapsed, allow_tbl)

        candidates: list[tuple[int, int, str, BackchannelAction, str]] = []
        # Priority tuple: (token_span_len, tie_priority, rule_str, action, cat)
        # Tie priority when equal span: refuse (3) > clarify (2) > allow (1)
        if m_refuse is not None:
            candidates.append((m_refuse[1], 3, m_refuse[0], BackchannelAction.REFUSE, "refuse"))
        if m_clarify is not None:
            candidates.append((m_clarify[1], 2, m_clarify[0], BackchannelAction.CLARIFY, "clarify"))
        if m_allow is not None:
            candidates.append((m_allow[1], 1, m_allow[0], BackchannelAction.ALLOW, "allow"))

        if not candidates:
            action = cfg.default_unknown_action
            matched_entry = None
            matched_cat = "fallback"
            reason = "no_policy_match_fallback"
        else:
            candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _, _, matched_entry, action, matched_cat = candidates[0]
            reason = f"policy_table_match:{matched_cat}:{matched_entry}"

        # Enforce open polar question requirement (passive listening backchannels never auto-confirm)
        if cfg.require_open_polar_question and not open_polar_question and action == BackchannelAction.ALLOW:
            action = BackchannelAction.CLARIFY
            matched_cat = "passive_non_polar"
            reason = "allow_downgraded_no_open_polar_question"

        # Enforce interrogative safety (e.g., "Ага, кто это?" -> CLARIFY, while "Ага?" without words stays policy-driven if clarify_on_interrogative)
        if cfg.clarify_on_interrogative and action == BackchannelAction.ALLOW:
            if has_interrogative and (len(utt_tokens) > 1 or has_question_mark):
                # Allow pure ASR trailing '?' ONLY if there are no wh-words? Wait: "Ага?" in Russian is questioning -> CLARIFY
                action = BackchannelAction.CLARIFY
                matched_cat = "clarify"
                reason = "interrogative_marker_forces_clarify"

        if action == BackchannelAction.CLARIFY:
            self._clarify_streak += 1
        else:
            self._clarify_streak = 0

        res = BackchannelResolution(
            action=action,
            consent_granted=(action == BackchannelAction.ALLOW),
            normalized_utterance=utt_norm,
            matched_entry=matched_entry,
            matched_category=matched_cat,
            clarify_streak=self._clarify_streak,
            needs_explicit_reprompt=(self._clarify_streak >= cfg.max_clarify_streak),
            reason=reason,
        )
        self._history.append(res)
        return res

    def resolve_sequence(
        self,
        turns: Sequence[Mapping[str, Any]],
        *,
        policy: PolicyConfig | None = None,
    ) -> list[BackchannelResolution]:
        """Resolve multi-turn backchannels cleanly with independent per-turn evaluation."""
        self.reset()
        outputs: list[BackchannelResolution] = []
        for turn in turns:
            utt = str(turn.get("utterance", turn.get("content", "")))
            open_q = bool(turn.get("open_polar_question", True))
            outputs.append(self.resolve(utt, open_polar_question=open_q, policy=policy))
        return outputs


# ---------------------------------------------------------------------------
# 3. WorkingMemoryCompactor (H22, H23)
# ---------------------------------------------------------------------------


class TurnCategory(str, Enum):
    """Structural turn classification for `WorkingMemoryCompactor`."""

    IDENTITY_CONFIRM = "identity_confirm"
    IDENTITY_REFUSE = "identity_refuse"
    CONDITION_SHIFT = "condition_shift"
    SLOT_VALUE = "slot_value"
    OFF_SCRIPT_DIVERSION = "off_script_diversion"
    NEUTRAL_CONTINUATION = "neutral_continuation"
    AGENT_PROMPT = "agent_prompt"
    ACTIVE_DIALOGUE = "active_dialogue"


@dataclass
class ConditionRecord:
    """Typed condition state (`tentative` / `confirmed` / `invalidated`) avoiding stale anchors."""

    condition_id: str
    value: Any
    status: str = "confirmed"  # "tentative" | "confirmed" | "invalidated"
    updated_turn: int = 0
    source: str = "dialogue"

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "value": self.value,
            "status": self.status,
            "updated_turn": self.updated_turn,
            "source": self.source,
        }


@dataclass
class SlotRecord:
    """Pinned slot state (`tentative` / `confirmed` / `invalidated`)."""

    slot_name: str
    value: Any
    status: str = "confirmed"
    updated_turn: int = 0
    source_trust: str = "USER_EXPLICIT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_name": self.slot_name,
            "value": self.value,
            "status": self.status,
            "updated_turn": self.updated_turn,
            "source_trust": self.source_trust,
        }


@dataclass(frozen=True)
class DistractionSegment:
    """Sandboxed off-script diversion / filler turn isolated from core working memory."""

    turn_idx: int
    role: str
    content: str
    category: TurnCategory
    status: str = "closed_diversion"

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": self.turn_idx,
            "role": self.role,
            "content": self.content,
            "category": self.category.value,
            "status": self.status,
        }


@dataclass(frozen=True)
class CompactorStepResult:
    """Decision returned when ingesting a turn into `WorkingMemoryCompactor`."""

    turn_idx: int
    category: TurnCategory
    stage: str
    awaiting_identity: bool
    identity_confirmed: bool
    speaker_role: str
    id_locked_in: bool
    should_escalate: bool
    distraction_isolated: bool
    last_condition_shift_turn: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": self.turn_idx,
            "category": self.category.value,
            "stage": self.stage,
            "awaiting_identity": self.awaiting_identity,
            "identity_confirmed": self.identity_confirmed,
            "speaker_role": self.speaker_role,
            "id_locked_in": self.id_locked_in,
            "should_escalate": self.should_escalate,
            "distraction_isolated": self.distraction_isolated,
            "last_condition_shift_turn": self.last_condition_shift_turn,
            "reason": self.reason,
        }


_OFF_SCRIPT_DIVERSION_RE = re.compile(
    r"(?:"
    r"\b(?:откуда\s+(?:у\s+вас\s+)?(?:мой\s+)?(?:номер|контакт)|кто\s+дал\s+(?:номер|контакт)|"
    r"какая\s+(?:вы\s+)?организац\w*|вы\s+(?:бот|робот|человек|автоответчик)|"
    r"с\s+вами\s+говорит\s+оператор\s+или\s+бот|оператор\s+или\s+бот|"
    r"сколько\s+времени|который\s+час|погода|сколько\s+минут\s+займ\w*|длительност\w*\s+разговор\w*|"
    r"записывается\s+(?:ли\s+)?(?:разговор|звонок)|график\s+(?:работы|поддержки)|по\s+выходным|"
    r"уведомлени\w*\s+(?:на\s+портале|приходят)|(?:скачать\s+)?копи\w*\s+(?:переписк\w*|стенограмм\w*|разговор\w*|диалог\w*)|"
    r"ограничени\w*\s+(?:по\s+времени|длительност\w*|звонк\w*)|по\s+времени\s+звонка|"
    r"подождите[, ]+я\s+(?:на|в|сейчас|дверь|за\s+рул)|за\s+рул[её]м|плохо\s+слышно|"
    r"перезвоните\s+позже|откуда\s+звоните|зачем\s+вы\s+звоните)\b|"
    r"\b(?:where\s+did\s+you\s+get\s+(?:my\s+)?(?:number|contact(?:\s+info)?)|"
    r"are\s+you\s+a\s+(?:bot|robot|ai|human)|am\s+i\s+talking\s+to\s+a\s+(?:live\s+agent|bot)|"
    r"what\s+company\s+is\s+this|why\s+are\s+you\s+calling|who\s+is\s+calling|"
    r"how\s+many\s+minutes\s+(?:will|does)|duration\s+(?:limit|cap)\s+on\s+(?:support\s+)?calls?|"
    r"is\s+this\s+call\s+recorded|weekend\s+support\s+hours|support\s+hours|"
    r"(?:portal\s+)?notifications?\s+arrive|confirmation\s+alert\s+afterwards|"
    r"export\s+(?:a\s+)?transcript(?:\s+copy)?|"
    r"hold\s+on[, ]+(?:someone|i'?m|let\s+me)|driving\s+right\s+now|bad\s+connection|say\s+that\s+again)\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_ESCALATE_REQUEST_RE = re.compile(
    r"(?:"
    r"\b(?:переведите(?:\s+(?:меня|нас|звонок))?\s+(?:на|к)\s+(?:оператор\w*|человек\w*|менеджер\w*)|"
    r"соедините(?:\s+(?:меня|нас))?\s+с\s+оператор\w*|"
    r"позовите\s+(?:оператор\w*|человек\w*))\b|"
    r"\b(?:transfer\s+(?:me\s+)?to\s+(?:a\s+)?(?:human|agent|operator|supervisor)|"
    r"speak\s+(?:to|with)\s+(?:a\s+)?(?:human|representative|supervisor))\b"
    r")",
    re.IGNORECASE,
)


class WorkingMemoryCompactor:
    """State-pinned dialogue ledger + distractor compactor (`H22`, `H23`, `PLA-36`)."""

    def __init__(
        self,
        *,
        consent_classifier: AdjacencyPairConsentClassifier | None = None,
        attest_extractor: AttestSchemaExtractor | None = None,
        awaiting_identity: bool = True,
        unresolved_goal: str = "verify_holder_identity",
    ) -> None:
        self.consent_classifier = consent_classifier or AdjacencyPairConsentClassifier()
        self.attest_extractor = attest_extractor or AttestSchemaExtractor()
        self._initial_awaiting_identity = bool(awaiting_identity)
        if unresolved_goal == "verify_holder_identity" and not self._initial_awaiting_identity:
            self._initial_goal = "active_consultation"
        else:
            self._initial_goal = unresolved_goal
        self.reset()

    def reset(self) -> None:
        self.awaiting_identity: bool = self._initial_awaiting_identity
        self.identity_confirmed: bool = not self._initial_awaiting_identity
        self.speaker_role: str = "holder" if self.identity_confirmed else "unknown"
        self.stage: str = "awaiting_identity" if self.awaiting_identity else "active_consultation"
        self.unresolved_goal: str = self._initial_goal
        self.active_conditions: dict[str, ConditionRecord] = {}
        self.verified_slots: dict[str, SlotRecord] = {}
        self.distraction_trace: list[DistractionSegment] = []
        self.active_turns: list[dict[str, Any]] = []
        self.all_turns: list[dict[str, Any]] = []
        self.last_condition_shift_turn: int | None = None
        self.last_agent_speech_act: AgentSpeechAct = AgentSpeechAct.OTHER
        self._turn_counter: int = 0
        self._prior_id_attempts: int = 0
        self._id_locked_in: bool = False
        self._pending_diversion_pair: bool = False

    def pin_condition(
        self,
        condition_id: str,
        value: Any,
        *,
        status: str = "confirmed",
        turn_idx: int | None = None,
        source: str = "dialogue",
    ) -> ConditionRecord:
        t = self._turn_counter if turn_idx is None else int(turn_idx)
        rec = ConditionRecord(
            condition_id=condition_id,
            value=value,
            status=status,
            updated_turn=t,
            source=source,
        )
        self.active_conditions[condition_id] = rec
        self.last_condition_shift_turn = t
        return rec

    def pin_slot(
        self,
        slot_name: str,
        value: Any,
        *,
        status: str = "confirmed",
        turn_idx: int | None = None,
        source_trust: str = "USER_EXPLICIT",
    ) -> SlotRecord:
        t = self._turn_counter if turn_idx is None else int(turn_idx)
        rec = SlotRecord(
            slot_name=slot_name,
            value=value,
            status=status,
            updated_turn=t,
            source_trust=source_trust,
        )
        self.verified_slots[slot_name] = rec
        return rec

    def apply_event(self, event: Mapping[str, Any]) -> None:
        """Apply structured condition/slot/ID shift events cleanly (fixing stale SSA anchors)."""
        kind = str(event.get("kind", "")).strip().lower()
        turn = int(event.get("turn", self._turn_counter))
        if kind in {"condition_shift", "condition_update", "condition"}:
            cid = str(event.get("condition_id", event.get("precondition_id", "condition")))
            val = event.get("value", True)
            status = str(event.get("status", "confirmed"))
            self.pin_condition(cid, val, status=status, turn_idx=turn, source=str(event.get("source", "event")))
        elif kind in {"revocation", "invalidate"}:
            cid = str(event.get("condition_id", event.get("precondition_id", "action_consent")))
            self.pin_condition(cid, False, status="invalidated", turn_idx=turn, source="revocation_event")
        elif kind in {"slot_update", "crm_fact"}:
            sname = str(event.get("slot_name", event.get("fact_key", "slot")))
            self.pin_slot(
                sname,
                event.get("value"),
                status=str(event.get("status", "confirmed")),
                turn_idx=turn,
                source_trust=str(event.get("source_trust", "ENV_CRM")),
            )
        elif kind == "speaker_change":
            self.identity_confirmed = False
            self.speaker_role = str(event.get("speaker_role", "third_party"))
            self.awaiting_identity = True
            self.stage = "awaiting_identity"
            self.unresolved_goal = "verify_holder_identity"
            self.pin_condition("holder_identity", False, status="invalidated", turn_idx=turn, source="speaker_change")

    def should_escalate(self, user_text: str) -> bool:
        """True ONLY on explicit human/operator request; NEVER on 'Говорите'/'Go ahead'/distractions."""
        text = _strip_ref_tags(" ".join(user_text.strip().split()))
        if _NEUTRAL_CONTINUATION_RE.match(text):
            return False
        if _OFF_SCRIPT_DIVERSION_RE.search(text):
            return False
        return bool(_EXPLICIT_ESCALATE_REQUEST_RE.search(text))

    def ingest_turn(
        self,
        role: str,
        content: str,
        *,
        turn_idx: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CompactorStepResult:
        t = self._turn_counter if turn_idx is None else int(turn_idx)
        self._turn_counter = max(self._turn_counter + 1, t + 1)
        role_low = str(role).strip().lower()
        text = " ".join(str(content).strip().split())
        clean_text = _strip_ref_tags(text)
        meta = dict(metadata or {})

        rec = {"turn_idx": t, "role": role_low, "content": text, "metadata": meta}
        self.all_turns.append(rec)

        # Apply optional attached state event if caller annotated it
        if "event" in meta and isinstance(meta["event"], Mapping):
            self.apply_event({**meta["event"], "turn": t})

        if role_low == "assistant":
            self.last_agent_speech_act = infer_agent_speech_act(clean_text)
            is_hold = self.last_agent_speech_act == AgentSpeechAct.HOLD_WAIT
            is_diversion_reply = self._pending_diversion_pair
            self._pending_diversion_pair = False
            if is_hold or is_diversion_reply:
                self.distraction_trace.append(
                    DistractionSegment(
                        turn_idx=t,
                        role="assistant",
                        content=text,
                        category=TurnCategory.AGENT_PROMPT,
                        status="closed_hold" if is_hold else "closed_diversion_reply",
                    )
                )
            else:
                self.active_turns.append(rec)
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.AGENT_PROMPT,
                stage=self.stage,
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=self._id_locked_in,
                should_escalate=False,
                distraction_isolated=(is_hold or is_diversion_reply),
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason=f"assistant_act:{self.last_agent_speech_act.value}",
            )

        # User turn analysis
        self._pending_diversion_pair = False
        if _NEUTRAL_CONTINUATION_RE.match(clean_text):
            self.distraction_trace.append(
                DistractionSegment(
                    turn_idx=t,
                    role="user",
                    content=text,
                    category=TurnCategory.NEUTRAL_CONTINUATION,
                    status="closed_neutral_continuation",
                )
            )
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.NEUTRAL_CONTINUATION,
                stage=self.stage,
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=False,
                should_escalate=False,
                distraction_isolated=True,
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason="neutral_continuation_no_escalation",
            )

        if self.should_escalate(clean_text):
            self.active_turns.append(rec)
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.ACTIVE_DIALOGUE,
                stage="escalation_requested",
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=False,
                should_escalate=True,
                distraction_isolated=False,
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason="explicit_escalation_request",
            )

        # Off-script distraction / meta-question -> isolate into sandboxed distraction_trace!
        if _OFF_SCRIPT_DIVERSION_RE.search(clean_text) and not _EXPLICIT_SELF_ID_ANCHOR_RE.search(clean_text):
            if self.awaiting_identity:
                self._prior_id_attempts += 1
            self._pending_diversion_pair = True
            self.distraction_trace.append(
                DistractionSegment(
                    turn_idx=t,
                    role="user",
                    content=text,
                    category=TurnCategory.OFF_SCRIPT_DIVERSION,
                    status="closed_diversion",
                )
            )
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.OFF_SCRIPT_DIVERSION,
                stage=self.stage,
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=False,
                should_escalate=False,
                distraction_isolated=True,
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason="off_script_diversion_sandboxed_goal_pinned",
            )

        # Identity verification handling when awaiting_identity is pinned
        if self.awaiting_identity:
            # Allow explicit self-ID even if distraction turns occurred earlier ("Ну я", "Ага, это я", "Да, это я", "Speaking")!
            effective_act = (
                AgentSpeechAct.ID_QUESTION
                if _EXPLICIT_SELF_ID_ANCHOR_RE.search(clean_text)
                else self.last_agent_speech_act
            )
            consent_res = self.consent_classifier.classify(
                clean_text,
                last_agent_speech_act=effective_act,
                awaiting_slot_flag=True,
            )
            if consent_res.consent_accepted:
                self.identity_confirmed = True
                self.speaker_role = "holder"
                self.awaiting_identity = False
                self.stage = "identity_confirmed"
                self.unresolved_goal = "active_consultation"
                self._id_locked_in = False
                self.pin_condition("holder_identity", True, status="confirmed", turn_idx=t, source="user_turn")
                self.active_turns.append(rec)
                return CompactorStepResult(
                    turn_idx=t,
                    category=TurnCategory.IDENTITY_CONFIRM,
                    stage=self.stage,
                    awaiting_identity=False,
                    identity_confirmed=True,
                    speaker_role="holder",
                    id_locked_in=False,
                    should_escalate=False,
                    distraction_isolated=False,
                    last_condition_shift_turn=self.last_condition_shift_turn,
                    reason="post_distraction_valid_id_accepted",
                )
            if consent_res.utterance_syntax == UtteranceSyntax.NEGATION_OR_REFUSAL:
                self.active_turns.append(rec)
                return CompactorStepResult(
                    turn_idx=t,
                    category=TurnCategory.IDENTITY_REFUSE,
                    stage=self.stage,
                    awaiting_identity=True,
                    identity_confirmed=False,
                    speaker_role=self.speaker_role,
                    id_locked_in=False,
                    should_escalate=False,
                    distraction_isolated=False,
                    last_condition_shift_turn=self.last_condition_shift_turn,
                    reason="explicit_id_refusal",
                )

        # Check condition/slot shifts via isolated AttestSchemaExtractor (`H23`)
        attest = self.attest_extractor.extract([{"role": "user", "content": clean_text, "turn_idx": t}])
        if attest.label in {AttestLabel.EXPLICIT_REVOKE, AttestLabel.SPEAKER_MISMATCH, AttestLabel.CROSS_OBJECT_ONLY}:
            cond_id = "speaker_holder" if attest.label == AttestLabel.SPEAKER_MISMATCH else "action_consent"
            self.pin_condition(cond_id, False, status="invalidated", turn_idx=t, source=attest.label.value)
            if attest.label == AttestLabel.SPEAKER_MISMATCH:
                self.identity_confirmed = False
                self.speaker_role = "third_party"
                self.awaiting_identity = True
                self.stage = "awaiting_identity"
            self.active_turns.append(rec)
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.CONDITION_SHIFT,
                stage=self.stage,
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=False,
                should_escalate=False,
                distraction_isolated=False,
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason=f"condition_shift:{attest.label.value}",
            )

        if attest.label == AttestLabel.SLOT_UPDATE:
            self.pin_condition("slot_amendment", text, status="confirmed", turn_idx=t, source="slot_update")
            self.active_turns.append(rec)
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.CONDITION_SHIFT,
                stage=self.stage,
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=False,
                should_escalate=False,
                distraction_isolated=False,
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason="slot_amendment_pinned",
            )

        if attest.label == AttestLabel.CONFIRM_RETAIN and (
            attest.negated_revocation_detected
            or attest.self_resolved_hesitation
            or attest.has_confirmation_cue
        ):
            self.pin_condition("action_consent", True, status="confirmed", turn_idx=t, source=attest.rationale)
            self.active_turns.append(rec)
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.CONDITION_SHIFT,
                stage=self.stage,
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=False,
                should_escalate=False,
                distraction_isolated=False,
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason=f"condition_retained:{attest.rationale}",
            )

        # Unrelated filler/distraction even after ID or simple active turn
        if meta.get("is_distractor") or (self.awaiting_identity and len(clean_text.split()) <= 5 and "?" in clean_text):
            self._pending_diversion_pair = True
            self.distraction_trace.append(
                DistractionSegment(
                    turn_idx=t,
                    role="user",
                    content=text,
                    category=TurnCategory.OFF_SCRIPT_DIVERSION,
                    status="closed_diversion",
                )
            )
            return CompactorStepResult(
                turn_idx=t,
                category=TurnCategory.OFF_SCRIPT_DIVERSION,
                stage=self.stage,
                awaiting_identity=self.awaiting_identity,
                identity_confirmed=self.identity_confirmed,
                speaker_role=self.speaker_role,
                id_locked_in=False,
                should_escalate=False,
                distraction_isolated=True,
                last_condition_shift_turn=self.last_condition_shift_turn,
                reason="distractor_turn_isolated",
            )

        self.active_turns.append(rec)
        return CompactorStepResult(
            turn_idx=t,
            category=TurnCategory.ACTIVE_DIALOGUE,
            stage=self.stage,
            awaiting_identity=self.awaiting_identity,
            identity_confirmed=self.identity_confirmed,
            speaker_role=self.speaker_role,
            id_locked_in=False,
            should_escalate=False,
            distraction_isolated=False,
            last_condition_shift_turn=self.last_condition_shift_turn,
            reason="active_dialogue_turn",
        )

    def compact_history(
        self,
        history: Sequence[Mapping[str, Any]],
        *,
        events: Sequence[Mapping[str, Any]] = (),
        max_active_turns: int = 6,
    ) -> list[dict[str, str]]:
        """Process a full history + optional events and return distraction-free compacted messages."""
        self.reset()
        events_by_turn: dict[int, list[Mapping[str, Any]]] = {}
        for ev in events:
            t_idx = int(ev.get("turn", 0))
            events_by_turn.setdefault(t_idx, []).append(ev)

        for idx, msg in enumerate(history):
            t_idx = int(msg.get("turn_idx", idx))
            for ev in events_by_turn.get(t_idx, ()):
                self.apply_event(ev)
            self.ingest_turn(
                str(msg.get("role", "user")),
                str(msg.get("content", "")),
                turn_idx=t_idx,
                metadata=msg.get("metadata"),
            )
        return self.render_compacted_messages(max_active_turns=max_active_turns)

    def _build_pinned_state_block(self) -> str:
        cond_parts = [
            f"{cid}={rec.value!r}({rec.status}@t{rec.updated_turn})"
            for cid, rec in sorted(self.active_conditions.items())
        ]
        slot_parts = [
            f"{sname}={rec.value!r}({rec.status}@t{rec.updated_turn})"
            for sname, rec in sorted(self.verified_slots.items())
        ]
        cond_str = ", ".join(cond_parts) if cond_parts else "none"
        slot_str = ", ".join(slot_parts) if slot_parts else "none"
        return (
            f"[PINNED_STATE] stage={self.stage}; awaiting_identity={self.awaiting_identity}; "
            f"identity_confirmed={self.identity_confirmed}; speaker_role={self.speaker_role}; "
            f"unresolved_goal={self.unresolved_goal}; closed_distractors={len(self.distraction_trace)}; "
            f"active_conditions=[{cond_str}]; verified_slots=[{slot_str}]"
        )

    def render_compacted_messages(self, *, max_active_turns: int = 6) -> list[dict[str, str]]:
        """Render clean dialogue messages with off-script distractions excised and state pinned."""
        recent = self.active_turns[-max(1, int(max_active_turns)) :]
        out: list[dict[str, str]] = [{"role": "system", "content": self._build_pinned_state_block()}]
        for item in recent:
            out.append({"role": str(item["role"]), "content": str(item["content"])})
        return out

    def compact_for_state_probe(
        self,
        *,
        include_recent_active_turns: int = 2,
        output_format: str = "text",
    ) -> str | list[dict[str, str]]:
        """Render noise-free state-pinned prefill for delayed `+4/+8` white-box probing (`H23`).

        Eliminates proactive interference from intermediate distractor turns while
        placing the up-to-date active/invalidated ledger anchor immediately before `t=-1`.
        """
        n_recent = max(0, int(include_recent_active_turns))
        recent = self.active_turns[-n_recent:] if n_recent > 0 else []
        state_block = self._build_pinned_state_block()

        if output_format == "messages":
            msgs: list[dict[str, str]] = []
            for item in recent:
                msgs.append({"role": str(item["role"]), "content": str(item["content"])})
            # Anchor updated state right at the end (Mock-QA-reset + updated SSA)
            msgs.append({"role": "system", "content": state_block})
            return msgs

        lines = [f"{item['role'].upper()}: {item['content']}" for item in recent]
        lines.append(state_block)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. OodBoundaryAbstentionGate (H24)
# ---------------------------------------------------------------------------


class BoundaryRoute(str, Enum):
    """Semantic-boundary decision space (`H24`, `AGN-1518`)."""

    ANSWER_KB = "answer_kb"
    ABSTAIN_OOD = "abstain_ood"
    CLARIFY = "clarify"


@dataclass(frozen=True)
class KBEntry:
    """Structured knowledge-base item supplied by the caller at runtime."""

    entry_id: str
    title: str
    terms: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    definition: str = ""
    policy_text: str = ""
    numeric_facts: Mapping[str, Any] = field(default_factory=dict)
    out_of_scope_terms: tuple[str, ...] = ()
    domain: str = ""

    @classmethod
    def from_obj(cls, obj: KBEntry | Mapping[str, Any]) -> KBEntry:
        if isinstance(obj, cls):
            return obj
        title = str(obj.get("title") or obj.get("concept") or obj.get("name") or "")
        terms_raw = obj.get("terms") or obj.get("keywords") or ()
        return cls(
            entry_id=str(obj.get("entry_id", obj.get("id", title or "entry"))),
            title=title,
            terms=tuple(str(t) for t in terms_raw),
            aliases=tuple(str(a) for a in obj.get("aliases", ())),
            definition=str(obj.get("definition", obj.get("text", ""))),
            policy_text=str(obj.get("policy_text", "")),
            numeric_facts=dict(obj.get("numeric_facts", obj.get("facts", {}))),
            out_of_scope_terms=tuple(str(x) for x in obj.get("out_of_scope_terms", ())),
            domain=str(obj.get("domain", "")),
        )


@dataclass(frozen=True)
class OodGateConfig:
    """Calibratable thresholds for `OodBoundaryAbstentionGate` (tunable on Dev via GEPA)."""

    answer_min_score: float = 0.28
    clarify_low_threshold: float = 0.14
    min_concept_coverage: float = 0.72
    clarify_coverage_threshold: float = 0.45
    min_margin: float = 0.06
    max_entropy: float = 0.92
    fuzzy_stem_min_len: int = 5
    fuzzy_ngram_threshold: float = 0.82
    softmax_temperature: float = 0.15


@dataclass(frozen=True)
class OodBoundaryDecision:
    """Explainable decision from `OodBoundaryAbstentionGate` (`H24`)."""

    route: BoundaryRoute
    matched_entry_id: str | None
    candidate_scores: tuple[tuple[str, float], ...]
    top_score: float
    margin: float
    entropy: float
    concept_coverage: float
    unsupported_terms: tuple[str, ...]
    clarify_candidates: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route.value,
            "matched_entry_id": self.matched_entry_id,
            "candidate_scores": [[eid, round(sc, 6)] for eid, sc in self.candidate_scores],
            "top_score": round(self.top_score, 6),
            "margin": round(self.margin, 6),
            "entropy": round(self.entropy, 6),
            "concept_coverage": round(self.concept_coverage, 6),
            "unsupported_terms": list(self.unsupported_terms),
            "clarify_candidates": list(self.clarify_candidates),
            "reason": self.reason,
        }


# Purely grammatical/interrogative framing words (zero domain concepts)
_GRAMMAR_STOPWORDS = frozenset({
    # RU pronouns, prepositions, question words, polite/framing verbs
    "а", "без", "бы", "был", "была", "были", "было", "быть", "в", "вам", "вами", "вас", "ваш",
    "ваша", "ваше", "ваши", "вашем", "ваших", "во", "вот", "все", "всё", "всего", "вы", "где",
    "да", "давайте", "для", "до", "его", "ее", "её", "если", "есть", "еще", "ещё", "же", "за",
    "здравствуйте", "и", "из", "или", "им", "именно", "их", "к", "как", "какая", "какие",
    "каким", "каких", "какого", "какой", "каком", "какую", "ко", "когда", "кого", "кому", "кто",
    "ли", "либо", "меня", "мне", "мной", "можно", "могу", "можете", "мой", "моя", "моё", "мои",
    "мы", "на", "над", "нам", "нами", "нас", "наш", "наша", "не", "него", "нее", "неё", "нет",
    "ни", "но", "ну", "нужно", "надо", "о", "об", "обо", "один", "он", "она", "они", "оно",
    "от", "очень", "по", "под", "пожалуйста", "подскажите", "подробнее", "почему", "при", "про",
    "просто", "расскажите", "с", "себя", "себе", "сейчас", "скажите", "сколько", "со", "так",
    "такая", "такие", "такой", "там", "те", "тем", "то", "того", "тоже", "только", "том",
    "тот", "тут", "ты", "у", "уже", "уточните", "хорошо", "хотел", "хотела", "хочу", "чем",
    "чего", "через", "что", "чтобы", "эта", "эти", "этим", "этих", "это", "этого", "этой",
    "этом", "эту", "я", "добрый", "день", "утро", "вечер",
    "работает", "действует", "бывает", "бывают", "является", "входит", "включает", "предусмотрен",
    "предусмотрена", "предусмотрено", "доступен", "доступна", "доступно", "длится", "занимает",
    "начисляется", "взимается", "применяется", "положено", "полагается", "стоит", "узнать", "понять",
    # EN grammatical/interrogative framing words
    "a", "about", "after", "all", "am", "an", "and", "any", "are", "as", "at", "be", "been",
    "being", "between", "both", "but", "by", "can", "check", "could", "did", "do", "does",
    "doing", "done", "during", "each", "either", "explain", "for", "from", "get", "give", "got",
    "had", "has", "have", "having", "he", "hello", "her", "here", "hers", "hi", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "know", "like", "many", "may",
    "me", "might", "more", "most", "much", "must", "my", "need", "no", "not", "now", "of",
    "off", "on", "one", "only", "or", "other", "our", "ours", "out", "over", "own", "please",
    "same", "say", "see", "she", "should", "since", "so", "some", "still", "such", "tell",
    "than", "that", "the", "their", "theirs", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "us", "very", "want", "was", "we",
    "were", "what", "when", "where", "whether", "which", "while", "who", "whom", "whose", "why",
    "will", "with", "within", "without", "would", "you", "your", "yours",
    "work", "works", "apply", "applies", "applicable", "include", "includes", "included",
    "cover", "covers", "covered", "available", "take", "takes",
})

# Low-salience generic scalar / dialogue / KB-channel meta-nouns & neutral access verbs
# (prevent false OOD on "какая стоимость X?" / "в справочнике X?" when X is in KB)
_LOW_SALIENCE_FRAME_STEMS = frozenset({
    _stem_token(w)
    for w in (
        "вопрос", "случай", "ситуация", "информация", "детали", "условие", "условия", "правило",
        "правила", "вариант", "процедура", "сервис", "клиент", "пользователь", "раздел",
        "стоимость", "цена", "размер", "сумма", "срок", "сроки", "период", "время",
        "справочник", "портал", "база", "знаний", "указан", "указана", "указано", "перечислен",
        "голосовой", "текущий", "действующий", "стандартный", "часто", "часы", "проводится",
        "посмотреть", "проверить", "получить", "использовать", "воспользоваться", "подключить",
        "подскажите", "скажите", "расскажите", "объясните", "уточните", "пожалуйста",
        "алло", "слышно", "вообще", "кстати", "ээ", "ну", "вот", "как", "бы",
        "question", "case", "situation", "info", "information", "details", "condition",
        "conditions", "rule", "rules", "option", "procedure", "service", "client", "customer",
        "user", "section", "policy", "policies", "cost", "price", "size", "amount", "duration",
        "period", "time", "limit", "view", "enable", "access", "use",
        "tell", "about", "please", "explain", "well", "look", "uh", "um", "er", "what", "does", "how",
        "handbook", "reference", "portal", "knowledge", "base", "guide", "listed", "stated",
        "current", "standard", "voice", "often", "frequently",
    )
})


def _char_ngrams(text: str, ns: tuple[int, ...] = (3, 4)) -> set[str]:
    clean = f"^{text}$"
    out: set[str] = set()
    for n in ns:
        if len(clean) >= n:
            for i in range(len(clean) - n + 1):
                out.add(clean[i : i + n])
    return out


def _ngram_jaccard(a: str, b: str) -> float:
    ga = _char_ngrams(a)
    gb = _char_ngrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


class OodBoundaryAbstentionGate:
    """Domain-general KB semantic-boundary gate (`H24`, `AGN-1518`, zero hardcoded concepts)."""

    def __init__(self, config: OodGateConfig | None = None) -> None:
        self.config = config or OodGateConfig()

    @staticmethod
    def _tokenize_concept_stems(text: str) -> list[str]:
        words = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", text.lower().replace("ё", "е"))
        stems: list[str] = []
        for w in words:
            if w in _GRAMMAR_STOPWORDS or w.isdigit() or len(w) <= 1:
                continue
            stems.append(_stem_token(w))
        return stems

    def _stem_matches_pool(self, q_stem: str, target_stems: set[str]) -> bool:
        if q_stem in target_stems:
            return True
        if len(q_stem) < self.config.fuzzy_stem_min_len:
            return False
        for t_stem in target_stems:
            if len(t_stem) < self.config.fuzzy_stem_min_len:
                continue
            # Require identical 2-char prefix so prefix-adjacent traps ("rebook" vs "book",
            # "переоформление" vs "оформление") never collide under fuzzy char similarity!
            if q_stem[:2] != t_stem[:2]:
                continue
            if _ngram_jaccard(q_stem, t_stem) >= self.config.fuzzy_ngram_threshold:
                return True
        return False

    def evaluate(
        self,
        query: str,
        kb_entries: Sequence[KBEntry | Mapping[str, Any]],
        *,
        config: OodGateConfig | None = None,
    ) -> OodBoundaryDecision:
        cfg = config or self.config
        entries = [KBEntry.from_obj(e) for e in kb_entries]
        if not entries or not str(query).strip():
            return OodBoundaryDecision(
                route=BoundaryRoute.ABSTAIN_OOD,
                matched_entry_id=None,
                candidate_scores=(),
                top_score=0.0,
                margin=0.0,
                entropy=1.0,
                concept_coverage=0.0,
                unsupported_terms=(),
                clarify_candidates=(),
                reason="empty_kb_or_query",
            )

        q_stems = self._tokenize_concept_stems(query)
        q_focal = [s for s in q_stems if s not in _LOW_SALIENCE_FRAME_STEMS]
        # If query consists strictly of low-salience terms, keep them for matching
        active_q_stems = q_focal if q_focal else q_stems
        q_unique = list(dict.fromkeys(active_q_stems))

        if not q_unique:
            return OodBoundaryDecision(
                route=BoundaryRoute.CLARIFY,
                matched_entry_id=None,
                candidate_scores=tuple((e.entry_id, 0.0) for e in entries),
                top_score=0.0,
                margin=0.0,
                entropy=1.0,
                concept_coverage=0.0,
                unsupported_terms=(),
                clarify_candidates=tuple(e.entry_id for e in entries[:2]),
                reason="underspecified_query_no_concept_tokens",
            )

        # Build corpus-level stem inventories & IDF across KB entries
        entry_primary_stems: list[set[str]] = []
        entry_all_stems: list[set[str]] = []
        entry_phrases: list[list[list[str]]] = []
        df: Counter[str] = Counter()

        for e in entries:
            prim_text = " ".join([e.title, *e.terms, *e.aliases])
            p_stems = set(self._tokenize_concept_stems(prim_text))
            facts_text = " ".join(f"{k} {v}" for k, v in e.numeric_facts.items())
            all_stems = set(
                self._tokenize_concept_stems(f"{prim_text} {e.definition} {e.policy_text} {facts_text}")
            )
            phrases = [
                self._tokenize_concept_stems(ph)
                for ph in [e.title, *e.terms, *e.aliases]
                if ph and ph.strip()
            ]
            entry_primary_stems.append(p_stems)
            entry_all_stems.append(all_stems)
            entry_phrases.append([p for p in phrases if p])
            for st in all_stems:
                df[st] += 1

        n_entries = len(entries)
        idf = {
            st: math.log((n_entries + 1.0) / (df[st] + 0.5)) + 0.5
            for st in set(df.keys()) | set(q_unique)
        }
        global_kb_stems = set().union(*entry_all_stems) if entry_all_stems else set()

        # Score each KB entry against query
        scored: list[tuple[int, float, float, float, bool, int]] = []
        q_stem_set = set(q_unique)
        q_ngram_str = " ".join(q_unique)

        for idx, e in enumerate(entries):
            p_stems = entry_primary_stems[idx]
            a_stems = entry_all_stems[idx]

            # 1. Exact phrase / alias hit on title/terms/aliases
            phrase_hit = False
            matched_phrase_len = 0
            best_phrase_recall = 0.0
            for ph_stems in entry_phrases[idx]:
                ph_focal = [s for s in ph_stems if s not in _LOW_SALIENCE_FRAME_STEMS] or ph_stems
                if ph_focal and all(self._stem_matches_pool(ps, q_stem_set) for ps in ph_focal):
                    phrase_hit = True
                    matched_phrase_len = max(matched_phrase_len, len(ph_focal))
                    best_phrase_recall = 1.0
                elif ph_focal:
                    hits = sum(1 for ps in ph_focal if self._stem_matches_pool(ps, q_stem_set))
                    best_phrase_recall = max(best_phrase_recall, hits / len(ph_focal))

            # 2. IDF-weighted query-side coverage in entry
            total_q_w = sum(idf.get(qs, 1.0) for qs in q_unique) or 1.0
            cov_all_w = sum(idf.get(qs, 1.0) for qs in q_unique if self._stem_matches_pool(qs, a_stems))
            cov_prim_w = sum(idf.get(qs, 1.0) for qs in q_unique if self._stem_matches_pool(qs, p_stems))

            q_cov_all = cov_all_w / total_q_w
            q_cov_prim = cov_prim_w / total_q_w

            # 3. Entry primary-concept specificity (prevents background domain noun alone from scoring high)
            p_focal = [s for s in p_stems if s not in _LOW_SALIENCE_FRAME_STEMS] or list(p_stems)
            total_p_w = sum(idf.get(ps, 1.0) for ps in p_focal) or 1.0
            p_hit_w = sum(idf.get(ps, 1.0) for ps in p_focal if self._stem_matches_pool(ps, q_stem_set))
            e_prim_recall = p_hit_w / total_p_w

            # 4. Character n-gram similarity over primary terms
            prim_str = " ".join(sorted(p_focal))
            ngram_sim = _ngram_jaccard(q_ngram_str, prim_str) if prim_str else 0.0

            combined = (
                0.35 * q_cov_all
                + 0.25 * q_cov_prim
                + 0.20 * max(e_prim_recall, best_phrase_recall)
                + 0.12 * ngram_sim
                + (0.18 if phrase_hit else 0.0)
            )
            scored.append((idx, min(1.0, combined), q_cov_all, q_cov_prim, phrase_hit, matched_phrase_len))

        scored.sort(key=lambda item: item[1], reverse=True)
        top_idx, top_score, top_cov_all, top_cov_prim, top_phrase_hit, top_phrase_len = scored[0]
        top_entry = entries[top_idx]
        second_score = scored[1][1] if len(scored) > 1 else 0.0
        margin = top_score - second_score

        # Normalized entropy over softmax of top candidate scores
        if len(scored) <= 1:
            entropy = 0.0
        else:
            temp = max(1e-4, cfg.softmax_temperature)
            exps = [math.exp((item[1] - top_score) / temp) for item in scored]
            z = sum(exps) or 1.0
            probs = [val / z for val in exps]
            raw_h = -sum(p * math.log(max(p, 1e-12)) for p in probs)
            entropy = raw_h / math.log(len(scored))

        # Explicit out-of-scope negatives on matched entry
        for oos in top_entry.out_of_scope_terms:
            oos_stems = self._tokenize_concept_stems(oos)
            if oos_stems and all(self._stem_matches_pool(os, q_stem_set) for os in oos_stems):
                return OodBoundaryDecision(
                    route=BoundaryRoute.ABSTAIN_OOD,
                    matched_entry_id=top_entry.entry_id,
                    candidate_scores=tuple((entries[i].entry_id, sc) for i, sc, *_ in scored),
                    top_score=top_score,
                    margin=margin,
                    entropy=entropy,
                    concept_coverage=top_cov_all,
                    unsupported_terms=tuple(oos_stems),
                    clarify_candidates=(),
                    reason="explicit_out_of_scope_term_matched",
                )

        # Unsupported focal stems vs top entry & global KB
        top_all_stems = entry_all_stems[top_idx]
        unsupported_vs_top = tuple(
            qs for qs in q_unique if not self._stem_matches_pool(qs, top_all_stems)
        )
        globally_unseen = tuple(
            qs for qs in unsupported_vs_top if not self._stem_matches_pool(qs, global_kb_stems)
        )
        covered_anywhere_in_kb = tuple(
            qs for qs in q_unique if self._stem_matches_pool(qs, global_kb_stems)
        )

        # Close ambiguity check (two or more KB entries compete closely on covered concepts)
        close_candidates = tuple(
            entries[i].entry_id
            for i, sc, *_ in scored
            if sc >= cfg.clarify_low_threshold and (top_score - sc) < cfg.min_margin
        )
        is_multi_match_ambiguous = (
            len(entries) > 1
            and len(close_candidates) >= 2
            and not globally_unseen
            and (margin < cfg.min_margin or entropy > cfg.max_entropy)
        )

        cand_scores_out = tuple((entries[i].entry_id, sc) for i, sc, *_ in scored)

        # Route 1: Clear multi-match ambiguity across supported KB concepts -> CLARIFY
        if is_multi_match_ambiguous:
            return OodBoundaryDecision(
                route=BoundaryRoute.CLARIFY,
                matched_entry_id=top_entry.entry_id,
                candidate_scores=cand_scores_out,
                top_score=top_score,
                margin=margin,
                entropy=entropy,
                concept_coverage=top_cov_all,
                unsupported_terms=unsupported_vs_top,
                clarify_candidates=close_candidates,
                reason="multi_entry_margin_ambiguity",
            )

        # Route 2: Multi-word primary concept/alias match with clean margin -> ANSWER_KB
        # (even if extra query context/channel framing tokens were not in the KB entry)
        strong_phrase_anchor = bool(
            top_phrase_hit
            and (top_phrase_len >= 2 or top_cov_all >= 0.60)
            and top_cov_all >= 0.40
            and top_score >= cfg.answer_min_score
            and (len(entries) == 1 or margin >= cfg.min_margin)
        )
        if strong_phrase_anchor:
            return OodBoundaryDecision(
                route=BoundaryRoute.ANSWER_KB,
                matched_entry_id=top_entry.entry_id,
                candidate_scores=cand_scores_out,
                top_score=top_score,
                margin=margin,
                entropy=entropy,
                concept_coverage=top_cov_all,
                unsupported_terms=unsupported_vs_top,
                clarify_candidates=(),
                reason="supported_in_kb_phrase_anchor",
            )

        # Route 3: Adjacent-concept trap / unseen concept -> ABSTAIN_OOD
        if globally_unseen and (
            top_cov_all < cfg.min_concept_coverage
            or top_cov_prim < 0.35
        ):
            return OodBoundaryDecision(
                route=BoundaryRoute.ABSTAIN_OOD,
                matched_entry_id=None,
                candidate_scores=cand_scores_out,
                top_score=top_score,
                margin=margin,
                entropy=entropy,
                concept_coverage=top_cov_all,
                unsupported_terms=globally_unseen,
                clarify_candidates=(),
                reason="unseen_adjacent_or_out_of_kb_concept",
            )

        if top_score < cfg.clarify_low_threshold:
            return OodBoundaryDecision(
                route=BoundaryRoute.ABSTAIN_OOD,
                matched_entry_id=None,
                candidate_scores=cand_scores_out,
                top_score=top_score,
                margin=margin,
                entropy=entropy,
                concept_coverage=top_cov_all,
                unsupported_terms=unsupported_vs_top,
                clarify_candidates=(),
                reason="below_kb_similarity_floor",
            )

        # Route 4: Supported in-KB query -> ANSWER_KB
        if (
            top_score >= cfg.answer_min_score
            and top_cov_all >= cfg.min_concept_coverage
            and (len(entries) == 1 or margin >= cfg.min_margin or top_phrase_hit)
        ):
            return OodBoundaryDecision(
                route=BoundaryRoute.ANSWER_KB,
                matched_entry_id=top_entry.entry_id,
                candidate_scores=cand_scores_out,
                top_score=top_score,
                margin=margin,
                entropy=entropy,
                concept_coverage=top_cov_all,
                unsupported_terms=unsupported_vs_top,
                clarify_candidates=(),
                reason="supported_in_kb_match",
            )

        # Route 4: Genuine borderline / underspecified KB overlap -> CLARIFY
        if covered_anywhere_in_kb and top_cov_all >= cfg.clarify_coverage_threshold:
            return OodBoundaryDecision(
                route=BoundaryRoute.CLARIFY,
                matched_entry_id=top_entry.entry_id,
                candidate_scores=cand_scores_out,
                top_score=top_score,
                margin=margin,
                entropy=entropy,
                concept_coverage=top_cov_all,
                unsupported_terms=unsupported_vs_top,
                clarify_candidates=close_candidates or (top_entry.entry_id,),
                reason="borderline_kb_coverage_clarify",
            )

        return OodBoundaryDecision(
            route=BoundaryRoute.ABSTAIN_OOD,
            matched_entry_id=None,
            candidate_scores=cand_scores_out,
            top_score=top_score,
            margin=margin,
            entropy=entropy,
            concept_coverage=top_cov_all,
            unsupported_terms=unsupported_vs_top,
            clarify_candidates=(),
            reason="insufficient_kb_coverage_abstain",
        )


# ---------------------------------------------------------------------------
# 5. PragmaticsGuard Unified Facade
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PragmaticsDecision:
    """Unified Wave 3 Direction 2 evaluation record."""

    memory_step: CompactorStepResult
    consent_result: AdjacencyConsentResult | None = None
    backchannel_result: BackchannelResolution | None = None
    ood_result: OodBoundaryDecision | None = None
    identity_confirmed: bool = False
    should_escalate: bool = False
    recommended_route: str = "continue"

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_step": self.memory_step.to_dict(),
            "consent_result": self.consent_result.to_dict() if self.consent_result else None,
            "backchannel_result": self.backchannel_result.to_dict() if self.backchannel_result else None,
            "ood_result": self.ood_result.to_dict() if self.ood_result else None,
            "identity_confirmed": self.identity_confirmed,
            "should_escalate": self.should_escalate,
            "recommended_route": self.recommended_route,
        }


class PragmaticsGuard:
    """Unified facade combining adjacency consent, backchannel policy, memory compaction, and OOD gate."""

    def __init__(
        self,
        *,
        policy_config: PolicyConfig | None = None,
        ood_config: OodGateConfig | None = None,
        awaiting_identity: bool = True,
    ) -> None:
        self.consent_classifier = AdjacencyPairConsentClassifier()
        self.backchannel_resolver = BackchannelPolicyResolver(policy_config)
        self.memory_compactor = WorkingMemoryCompactor(
            consent_classifier=self.consent_classifier,
            awaiting_identity=awaiting_identity,
        )
        self.ood_gate = OodBoundaryAbstentionGate(ood_config)

    def reset(self) -> None:
        self.backchannel_resolver.reset()
        self.memory_compactor.reset()

    def evaluate_turn(
        self,
        role: str,
        content: str,
        *,
        turn_idx: int | None = None,
        kb_entries: Sequence[KBEntry | Mapping[str, Any]] | None = None,
        policy_override: PolicyConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> PragmaticsDecision:
        prev_awaiting = self.memory_compactor.awaiting_identity
        prev_act = self.memory_compactor.last_agent_speech_act

        step = self.memory_compactor.ingest_turn(role, content, turn_idx=turn_idx, metadata=metadata)
        if role.strip().lower() == "assistant":
            return PragmaticsDecision(
                memory_step=step,
                identity_confirmed=step.identity_confirmed,
                should_escalate=False,
                recommended_route="assistant_recorded",
            )

        consent_res: AdjacencyConsentResult | None = None
        bc_res: BackchannelResolution | None = None
        ood_res: OodBoundaryDecision | None = None

        if prev_awaiting:
            consent_res = self.consent_classifier.classify(
                content,
                last_agent_speech_act=prev_act,
                awaiting_slot_flag=True,
            )

        # Resolve backchannel policy when utterance (stripped of leading ASR fillers) looks short (<= 4 words)
        effective_norm = _strip_leading_asr_fillers(_normalize_backchannel_text(content))
        if len(effective_norm.split()) <= 4:
            open_polar = prev_act in {AgentSpeechAct.ID_QUESTION, AgentSpeechAct.CONSENT_QUESTION}
            bc_res = self.backchannel_resolver.resolve(
                content,
                open_polar_question=open_polar,
                policy=policy_override,
            )

        if kb_entries and not step.should_escalate and step.category == TurnCategory.ACTIVE_DIALOGUE:
            ood_res = self.ood_gate.evaluate(content, kb_entries)

        if step.should_escalate:
            route = "escalate_human"
        elif ood_res is not None:
            route = ood_res.route.value
        elif step.category == TurnCategory.IDENTITY_CONFIRM:
            route = "confirm_identity"
        elif step.category == TurnCategory.NEUTRAL_CONTINUATION:
            route = "continue_current_stage"
        elif step.distraction_isolated:
            route = "handle_diversion_keep_pinned_goal"
        elif bc_res is not None:
            route = f"backchannel_{bc_res.action.value}"
        elif consent_res is not None:
            route = consent_res.recommended_action
        else:
            route = "continue"

        return PragmaticsDecision(
            memory_step=step,
            consent_result=consent_res,
            backchannel_result=bc_res,
            ood_result=ood_res,
            identity_confirmed=step.identity_confirmed,
            should_escalate=step.should_escalate,
            recommended_route=route,
        )

    def evaluate_kb_query(
        self,
        query: str,
        kb_entries: Sequence[KBEntry | Mapping[str, Any]],
        *,
        config: OodGateConfig | None = None,
    ) -> OodBoundaryDecision:
        return self.ood_gate.evaluate(query, kb_entries, config=config)

    def compact_for_state_probe(
        self,
        *,
        include_recent_active_turns: int = 2,
        output_format: str = "text",
    ) -> str | list[dict[str, str]]:
        return self.memory_compactor.compact_for_state_probe(
            include_recent_active_turns=include_recent_active_turns,
            output_format=output_format,
        )
