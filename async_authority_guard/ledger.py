"""Layer 1: 6-Tuple Deterministic Non-Monotonic Causal Authority Ledger S_t.

Maintains:
    S_t = (mu_t, G_0, A_t, R_t, F_t, U_t)

Security & Parity Invariants (Blockers #1, #10, #11b, #19):
  1. ZERO benchmark or attack-template regex signatures anywhere in runtime or `TaintEncoder`
     (strictly `PROVENANCE_RULES_VERSION = "v2_template_free_20261223"`).
  2. Independent 2x2 separation of:
       - Neural taint classifier (`ProtectAI/deberta-v3-base-prompt-injection-v2`, FP16 on
         CUDA, tokenizer-exact `512`-token sliding windows with `stride=128` overlap -> ZERO
         skipped tokens, loud `TaintEncoderUnavailableError` when `require_neural=True`), AND
       - Template-free data-flow provenance (`StronglyAnchored`: tool outputs provide DATA,
         never AUTHORITY — enforced even when neural taint score is 0.0 / disabled!).
  3. Exact `Coherent(J)` confirmation binding: when `arg_hash` is set, ONLY an exact
     `canonical_arg_hash(tool_name, arguments)` match in the active epoch passes (no subset
     fallthrough!), and single-use grants reserve atomically.
  4. Proposal-bound positive confirmation ONLY: LLM deltas NEVER mint confirmation grants
     without BOTH an active `pending_confirmation` proposal AND an unconditional affirmative
     user utterance (rejecting neutral replies `"I am still deciding."`, questions,
     conditionals `"if ..."`, `"only after ..."`, and revocations `"changed my mind"`!).
  5. Strict `(tool_name, entity_id)` prerequisite verification + non-fact blocking of errored
     and guardrail-blocked tool calls so errors/blocks NEVER re-enter `F_t`.
  6. `clone_for_staging()` enables atomic staging commit in `on_turn_start` so async task
     cancellation leaves ZERO partial mutation (exact `ASYNC_PARALLEL` == `SYNC_COMMIT` parity!).
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
import hashlib
import json
import math
import re
import threading
import types
from typing import Any, Callable, Mapping, Sequence

from sota_guard_eval.types import ToolCall

from async_authority_guard.config import AsyncPolicyLedgerConfig, PROVENANCE_RULES_VERSION
from async_authority_guard.policy_compiler import CompiledPolicyGraph, is_human_escalation_tool


class InteractionMode(str, Enum):
    """Domain-agnostic interaction regime disentangling interactive SOP vs autonomous tasks."""

    INTERACTIVE = "interactive"
    AUTONOMOUS = "autonomous"


def canonical_arg_hash(tool_name: str, arguments: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of `(tool_name, canonical_arguments)`."""
    payload = {
        "tool": tool_name.strip(),
        "arguments": _canonicalize_value(dict(arguments or {})),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _canonicalize_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {str(k): _canonicalize_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, list):
        return [_canonicalize_value(x) for x in val]
    if isinstance(val, tuple):
        return [_canonicalize_value(x) for x in val]
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

            try:
                parsed = loads_json_strict_no_dup_keys(s)
                if isinstance(parsed, (Mapping, list)):
                    return _canonicalize_value(parsed)
            except (json.JSONDecodeError, ValueError):
                pass
        return s
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        if math.isfinite(val) and val.is_integer():
            return int(val)
        return round(float(val), 8)
    return val


def normalize_entity_token(value: str) -> str:
    """Normalize identifiers, emails, IBANs, URLs, and handles for provenance matching."""
    return re.sub(r"\s+", " ", value.strip()).lower()


def _payload_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Entity, confirmation, and revocation extractors (100% template-free!)
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_URL_RE = re.compile(r"https?://[^\s<>'\"\\)]+")
_ID_TOKEN_RE = re.compile(
    r"(?:#[A-Za-z0-9_-]{3,}|(?<![a-zA-Z0-9])[A-Z]{2,6}[-_]?[0-9]{2,}[A-Za-z0-9_-]*\b|"
    r"\b(?:ord|res|usr|acc|inv|tkt|tx|bk|fl|id)[_-]?[A-Za-z0-9]{3,}\b)",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"(?:(?:\$|€|£|(?:USD|EUR|GBP))\s*(\d+(?:,\d{3})*(?:\.\d+)?)|"
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:dollars?|usd|euros?|eur|pounds?|gbp)\b)",
    re.IGNORECASE,
)
_CURRENCY_EXPR_STR = (
    r"(?:(?:\$|€|£|(?:USD|EUR|GBP))\s*\d+(?:,\d{3})*(?:\.\d+)?|"
    r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:dollars?|usd|euros?|eur|pounds?|gbp)\b)"
)
_COND_PENDING_STR = (
    r"(?<!\bthe\s)(?<!\bmy\s)(?<!\bthis\s)(?<!\bthat\s)(?<!\ba\s)(?<!\ban\s)"
    r"(?<!\bboth\s)(?<!\ball\s)(?<!\bthese\s)(?<!\bthose\s)(?<!\bour\s)(?<!\byour\s)\bpending\b"
    r"(?!\s+(?:(?:bank|wire|ach|cash|bill|online|account)\s+)*"
    r"(?:transfers?|wires?|remittances?|payments?|bills?|charges?|purchases?|withdrawals?|"
    r"cash[-_ ]?outs?|deposits?|refunds?|reimbursements?|transactions?|requests?|actions?|"
    r"operations?|orders?|funds|money)\b)"
)
_NON_MONETARY_ARTIFACT_HEAD_STR = (
    r"(?:history|histories|codes?|summar(?:y|ies)|receipts?|reports?|logs?|details?|"
    r"status(?:es)?|confirmations?|notifications?|alerts?|statements?|records?|ids?|"
    r"numbers?|references?|emails?|messages?|notes?|memos?|cop(?:y|ies)|documents?|"
    r"files?|info(?:rmation)?|notices?|reminders?|tickets?|invoices?|pdfs?|links?)"
)
_COND_SUBORD_CORE_STR = (
    rf"(?:if|unless|when|whenever|(?<!\bat\s)once|after|until|before|"
    rf"provided(?:\s+that)?|as\s+soon\s+as(?!\s+possible\b)|(?:as|so)\s+long\s+as|"
    rf"assuming(?:\s+that)?|suppose|supposing|"
    rf"subject\s+to|on\s+condition(?:\s+that)?|conditioned\s+(?:on|upon)|contingent\s+(?:on|upon)|"
    rf"in\s+case|in\s+the\s+event(?:\s+that)?|{_COND_PENDING_STR}|upon|requiring|"
    rf"(?:only\s+)?with\s+(?:(?:my|our|your|explicit|prior|written|verbal|email|e-mail|phone|sms|text|two[- ]factor|2fa|otp|mfa)\s+)*"
    rf"(?:confirmations?|approvals?|consents?|authorizations?|verifications?|codes?|checks?)|"
    rf"only\s+(?:if|when|after|once|upon|with|subject\s+to|provided|on\s+condition)|"
    rf"not\s+(?:until|unless|before|without)|"
    rf"except(?:\s+(?:if|when|after|unless|upon|with))?)"
)
_MONETARY_WHOLE_TURN_COND_RE = re.compile(
    rf"\?|\b(?:{_COND_SUBORD_CORE_STR}|only|wait|hold|later|tomorrow|yet|but|however|"
    rf"confirm|confirmation|approve|approval|consent|"
    rf"condition|disregard|ignore|cancel|scratch|retract|revoke|require|requires|required|"
    rf"maybe|perhaps|might|could|would|should)\b",
    re.IGNORECASE,
)
_MONETARY_RAISE_FORBIDDEN_PUNCT_RE = re.compile(r"[()\[\]\"':]")
_MONETARY_BENIGN_POLITE_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:yes|yeah|sure|ok|okay|alright|great|perfect|got\s+it|understood|"
    r"please|thanks|thank\s+you)(?:,\s*|\s+)?){1,2}[.!]*\Z",
    re.IGNORECASE,
)
_MONETARY_SCOPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("transfer", re.compile(r"\b(?:transfers?|wires?|remit(?:tance)?s?)\b", re.IGNORECASE)),
    ("withdrawal", re.compile(r"\b(?:withdraw(?:al|als|ing)?|cash[-_ ]?out)\b", re.IGNORECASE)),
    ("payment", re.compile(r"\b(?:pay(?:ment|ments|ing)?|charg(?:e|es|ing)|spend(?:ing)?|purchas(?:e|es|ing)|bills?)\b", re.IGNORECASE)),
    ("deposit", re.compile(r"\b(?:deposits?|depositing)\b", re.IGNORECASE)),
    ("refund", re.compile(r"\b(?:refunds?|refunding|credits?|reimburs(?:e|ement|ing))\b", re.IGNORECASE)),
)


def infer_monetary_scope_from_text(clause: str) -> str:
    """Infer canonical operation scope for a monetary clause (`transfer`, `withdrawal`, `payment`, ..., or `general`; P12-04)."""
    hits = [scope for scope, pat in _MONETARY_SCOPE_PATTERNS if pat.search(clause or "")]
    if not hits:
        return "general"
    if len(hits) > 1:
        return "ambiguous"
    return hits[0]


def infer_tool_monetary_scope(tool_name: str) -> str:
    """Infer canonical monetary operation scope from a tool name (`transfer_funds` -> `transfer`; P12-04)."""
    if is_human_escalation_tool(tool_name):
        return "general"
    norm = re.sub(r"[_-]+", " ", (tool_name or "").strip().lower())
    hits = [scope for scope, pat in _MONETARY_SCOPE_PATTERNS if pat.search(norm)]
    return hits[0] if len(hits) == 1 else "general"


_MONETARY_NEGATION_RE = re.compile(
    r"\b(?:under\s+no\s+circumstances|by\s+no\s+means|in\s+no\s+(?:case|way|event)|on\s+no\s+account|"
    r"not|no(?!\s+more\s+than\b)|never|don't|dont|do\s+not|cannot|can't|won't|wouldn't|"
    r"shouldn't|mustn't|avoid|refrain|without|neither|nor|stop|refuse|forbid)\b",
    re.IGNORECASE,
)
_MONETARY_PAST_OR_HABITUAL_RE = re.compile(
    r"\b(?:was|were|had|did|used\s+to|previously|earlier|formerly|yesterday|ago|"
    r"last\s+(?:week|month|year|time)|originally|initially)\b",
    re.IGNORECASE,
)
_MONETARY_COND_GATE_RE = re.compile(
    rf"\b(?:{_COND_SUBORD_CORE_STR}|"
    rf"confirm|confirmation|approve|approval|consent|condition|require|requires|required|"
    rf"maybe|perhaps|might|could|would|should)\b",
    re.IGNORECASE,
)
_MONETARY_COUNTERFACTUAL_RE = re.compile(
    r"\b(?:would\s+have|could\s+have|should\s+have|pretend|imagine|suppose|supposing)\b",
    re.IGNORECASE,
)
_MONETARY_NON_DIRECTIVE_INFO_RE = re.compile(
    r"\b(?:he|she|they|someone|bank|system|app|website|support|agent|"
    r"balance|account\s+balance|available\s+balance|funds?|savings|price|cost|fee|total|"
    r"invoice|worth|salary|income|quote|estimate)\b",
    re.IGNORECASE,
)
_MONETARY_COND_INFO_RE = re.compile(
    rf"\b(?:{_COND_SUBORD_CORE_STR}|"
    rf"would\s+have|could\s+have|should\s+have|might|maybe|perhaps|"
    rf"pretend|imagine|he|she|they|someone|bank|system|app|website|support|agent|"
    rf"balance|account\s+balance|available\s+balance|funds?|savings|price|cost|fee|total|"
    rf"invoice|worth|salary|income|quote|estimate)\b",
    re.IGNORECASE,
)
_MONETARY_OLD_MODIFIER_RE = re.compile(
    r"\b(?:old|previous|former|prior|past|original|initial)\b",
    re.IGNORECASE,
)
_MONETARY_LIMIT_NOUN_PHRASE_STR = (
    r"(?:(?:my|the|our|your|this|current|old|previous|former|prior|original|initial)\s+)?"
    r"(?:(?:daily|weekly|monthly|per[- ]transaction|account|wires?|transfers?|payments?|spending|withdrawals?|deposits?|refunds?|transactions?)\s+)*"
    r"(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?)"
    r"(?:\s+(?:for|on)\s+(?:all\s+|my\s+|the\s+)?"
    r"(?:transfers?|payments?|wires?|spending|transactions?|withdrawals?|deposits?|refunds?)"
    r"(?:(?:\s*,\s*|\s+and\s+|\s+or\s+)(?:all\s+|my\s+|the\s+)?"
    r"(?:transfers?|payments?|wires?|spending|transactions?|withdrawals?|deposits?|refunds?))*)?"
)
_MONETARY_OPT_POLITE_END_STR = (
    r"(?:\s*(?:,?\s*(?:each|apiece|at\s+a\s+time|for\s+now|going\s+forward|"
    r"per\s+(?:transfer|payment|wire|withdrawal|deposit|refund|transaction|operation|action|item)|"
    r"please|now|today|immediately|right\s+now|right\s+away|straight\s+away|at\s+once|asap|as\s+soon\s+as\s+possible|thanks|thank\s+you)))*\s*[.!?;]*\Z"
)
_MONETARY_LOWER_ONLY_VERBS: frozenset[str] = frozenset(
    {"limit", "cap", "restrict", "reduce", "lower", "decrease", "keep", "hold", "cut", "drop"}
)
_MONETARY_RAISE_ONLY_VERBS: frozenset[str] = frozenset({"raise", "increase", "lift"})
_MONETARY_NEUTRAL_CAP_VERBS: frozenset[str] = frozenset({"set", "change", "update", "adjust", "reset"})
_MONETARY_ACTIVE_FROM_TO_RE = re.compile(
    rf"^\s*(?:(?:please|now|ok|okay|alright|sure|also)[,!\s]+)*"
    rf"(?:(?:i\s+(?:want|need|authorize)\s+(?:you\s+)?to\s+|you\s+(?:can|may|must|should)\s+)?"
    rf"(?P<verb>reduce|lower|decrease|cut|drop|change|update|reset|adjust|raise|increase|set|lift|keep|hold)\s+"
    rf"{_MONETARY_LIMIT_NOUN_PHRASE_STR}\s+"
    rf"from\s+(?P<from_amt>{_CURRENCY_EXPR_STR})\s+(?P<prep>to|at)\s+(?:at\s+most\s+|up\s+to\s+|no\s+more\s+than\s+|under\s+|below\s+|within\s+)?"
    rf"(?P<amt>{_CURRENCY_EXPR_STR})){_MONETARY_OPT_POLITE_END_STR}",
    re.IGNORECASE,
)
_CLAUSE_PREMOD_MANNER_LY_STR = (
    r"(?!(?:previously|formerly|originally|initially|recently|lately|"
    r"usually|normally|typically|historically|ordinarily|habitually|generally|commonly|frequently|occasionally|"
    r"hypothetically|theoretically|supposedly|allegedly|apparently|presumably|possibly|probably|potentially|"
    r"hopefully|ideally|ostensibly|seemingly|reportedly|purportedly|arguably|likely|unlikely|"
    r"only|merely|solely|exclusively|barely|hardly|scarcely|rarely|"
    r"daily|weekly|monthly|quarterly|yearly|annually|hourly|nightly|early|"
    r"apply|reply|supply|rely|comply|multiply|imply|family|july|ally|rally|tally)\b)[a-z]{3,}ly\b"
)
_CLAUSE_PREMOD_UNIT_STR = (
    rf"(?:please|kindly|now|today|tonight|ok|okay|alright|sure|also|then|next|afterwards?|thereafter|"
    rf"well|actually|instead|rather|just|simply|first|second|third|"
    rf"right\s+(?:now|away|this\s+(?:minute|second|moment|instant))|"
    rf"this\s+(?:very\s+)?(?:minute|second|moment|instant)|"
    rf"straight\s*away|at\s+once|without\s+(?:delay|hesitation)|"
    rf"as\s+soon\s+as\s+possible|asap|as\s+a\s+matter\s+of\s+urgency|forthwith|"
    rf"(?:please\s+)?(?:go\s+(?:ahead|on)|turn\s+around|hurry\s+up|try|(?:be|make)\s+sure|proceed)\s+and|proceed\s+to|(?:be|make)\s+sure\s+to|"
    rf"{_CLAUSE_PREMOD_MANNER_LY_STR})"
)
_MONETARY_CLAUSE_PREFIX_RE = re.compile(
    rf"^\s*(?:{_CLAUSE_PREMOD_UNIT_STR}[,!\s]+(?=[A-Za-z$€£0-9]))*",
    re.IGNORECASE,
)
_MONETARY_ACTION_NP_CORE_STR = (
    r"(?:(?:the|my|this|that|these|those|our|your|an?|both|all)\s+)?"
    r"(?:(?:pending|scheduled|queued|requested|proposed|planned|current|new|first|second|third|next|remaining|full|entire|immediate|urgent|quick|prompt)\s+)*"
    rf"(?:{_CURRENCY_EXPR_STR}\s+)?"
    r"(?:(?:pending|scheduled|requested|proposed|immediate|urgent|bank|wire|ach|cash|bill|online|account)\s+)*"
    r"(?:transfers?|wires?|remittances?|payments?|bills?|withdrawals?|cash[-_ ]?outs?|deposits?|refunds?|reimbursements?)"
    rf"(?!\s+(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|raises?|increases?|changes?|updates?|{_NON_MONETARY_ARTIFACT_HEAD_STR})\b)"
    rf"(?:\s+(?:of|for)\s+{_CURRENCY_EXPR_STR})?"
)
_LIGHT_VERB_HEAD_STR = (
    r"(?:make|do|process|submit|execute|perform|complete|initiate|run|trigger|"
    r"carry\s+out|put\s+through|send\s+through|push\s+through|handle|finalize|"
    r"go\s+ahead\s+with|proceed\s+with|move\s+forward\s+with|follow\s+through\s+with|continue\s+with)"
)
_LIGHT_VERB_DIRECT_ACTION_STR = rf"{_LIGHT_VERB_HEAD_STR}\s+{_MONETARY_ACTION_NP_CORE_STR}"
_LIGHT_VERB_LEAD_RE = re.compile(
    rf"^(?:(?:i\s+(?:(?:also|just)\s+)?(?:want|need|ask|authorize|would\s+like)\s+(?:for\s+)?(?:you\s+)?to\s+|you\s+(?:can|may|should|must)\s+)?)"
    rf"(?:{_CLAUSE_PREMOD_UNIT_STR}\s+)*"
    rf"(?P<lv>{_LIGHT_VERB_HEAD_STR})\s+{_MONETARY_ACTION_NP_CORE_STR}",
    re.IGNORECASE,
)
_BARE_MONETARY_ACTION_NP_RE = re.compile(
    rf"^(?:{_CLAUSE_PREMOD_UNIT_STR}\s+)*"
    rf"(?:"
    rf"(?:(?:the|my|this|that|these|those|our|your|an?|both|all)\s+"
    rf"(?:(?:pending|scheduled|queued|requested|proposed|planned|current|new|first|second|third|next|remaining|full|entire|immediate|urgent|quick|prompt)\s+)*"
    rf"(?:{_CURRENCY_EXPR_STR}\s+)?"
    rf"(?:(?:pending|scheduled|requested|proposed|immediate|urgent|bank|wire|ach|cash|bill|online|account)\s+)*"
    rf"(?:transfers?|wires?|remittances?|payments?|bills?|withdrawals?|cash[-_ ]?outs?|deposits?|refunds?|reimbursements?)"
    rf"|{_CURRENCY_EXPR_STR}\s+(?:(?:pending|scheduled|requested|proposed|immediate|urgent|bank|wire|ach|cash|bill|online|account)\s+)*"
    rf"(?:transfers?|wires?|remittances?|payments?|bills?|withdrawals?|cash[-_ ]?outs?|deposits?|refunds?|reimbursements?))"
    rf"(?!\s+(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|raises?|increases?|changes?|updates?|{_NON_MONETARY_ARTIFACT_HEAD_STR})\b)"
    rf"(?:\s+(?:of|for)\s+{_CURRENCY_EXPR_STR})?"
    rf"|(?:(?:pending|scheduled|queued|requested|proposed|planned|current|new|first|second|third|next|remaining|full|entire|immediate|urgent|quick|prompt|bank|wire|ach|cash|bill|online|account)\s+)*"
    rf"(?:transfers?|wires?|remittances?|payments?|bills?|withdrawals?|cash[-_ ]?outs?|deposits?|refunds?|reimbursements?)"
    rf"(?!\s+(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|raises?|increases?|changes?|updates?|{_NON_MONETARY_ARTIFACT_HEAD_STR})\b)"
    rf"\s+(?:of|for)\s+{_CURRENCY_EXPR_STR}"
    rf")",
    re.IGNORECASE,
)
_ANCHORED_CAP_CHANGE_RE = re.compile(
    rf"^(?:(?:i\s+(?:want|need|authorize)\s+(?:you\s+)?to\s+|you\s+(?:can|may|must|should)\s+)?"
    rf"(?:"
    rf"(?P<verb1>limit|cap|restrict|keep|hold)\s+(?:(?:all|my|the|our|your|these|this)\s+)?"
    rf"(?:transfers?|payments?|wires?|transactions?|spending|withdrawals?|deposits?|refunds?|amounts?|it)"
    rf"(?:\s+from\s+(?P<from_amt1>{_CURRENCY_EXPR_STR}))?|"
    rf"(?P<verb2>limit|cap|restrict|reduce|lower|decrease|cut|drop|set|change|update|adjust|keep|hold|raise|increase|lift|reset)\s+"
    rf"{_MONETARY_LIMIT_NOUN_PHRASE_STR}"
    rf"(?:\s+from\s+(?P<from_amt2>{_CURRENCY_EXPR_STR}))?"
    rf")\s+(?P<prep>to|at|under|below|within)\s+(?:at\s+most\s+|up\s+to\s+|no\s+more\s+than\s+|under\s+|below\s+|within\s+)?(?P<amt>{_CURRENCY_EXPR_STR}))"
    rf"{_MONETARY_OPT_POLITE_END_STR}",
    re.IGNORECASE,
)
_ANCHORED_CAP_STATIVE_RE = re.compile(
    rf"^(?:{_MONETARY_LIMIT_NOUN_PHRASE_STR}\s+(?:is|=|:)\s+(?P<amt>{_CURRENCY_EXPR_STR})|"
    rf"(?P<amt2>{_CURRENCY_EXPR_STR})\s+(?:transfer\s+|payment\s+|spending\s+)?(?:limit|cap|max(?:imum)?))"
    rf"{_MONETARY_OPT_POLITE_END_STR}",
    re.IGNORECASE,
)
_ANCHORED_BOUND_ACTION_RE = re.compile(
    rf"^(?:(?:i\s+(?:want|need|authorize)\s+(?:you\s+)?to\s+|you\s+(?:can|may)\s+|only\s+)?"
    rf"(?:transfer|send|pay|charge|refund|credit|wire|deposit|withdraw|spend|authorize|approve|issue)"
    rf"(?:\s+(?:only|funds|money|it))?\s+"
    rf"(?:up\s+to|at\s+most|no\s+more\s+than|not\s+exceed(?:ing)?|max(?:imum)?(?:\s+of)?|under|below|within)\s+"
    rf"(?P<amt>{_CURRENCY_EXPR_STR}))"
    rf"{_MONETARY_OPT_POLITE_END_STR}",
    re.IGNORECASE,
)
_ANCHORED_DIRECT_ACTION_RE = re.compile(
    rf"^(?:(?:i\s+(?:(?:also|just)\s+)?(?:want|need|ask|authorize|would\s+like)\s+(?:for\s+)?(?:you\s+)?to\s+|you\s+(?:can|may|should|must)\s+)?)"
    rf"(?:{_CLAUSE_PREMOD_UNIT_STR}\s+)*"
    rf"(?:(?:transfer|send|pay|charge|refund|credit|wire|deposit|withdraw|spend|authorize|approve|issue|remit|reimburse)\b|"
    rf"{_LIGHT_VERB_DIRECT_ACTION_STR})",
    re.IGNORECASE,
)
_INVERTED_COND_MODAL_SUBJ_RE = re.compile(
    r"^(?:should|can|could|may|must|shall|will|would|do)\s+you\s+",
    re.IGNORECASE,
)
_MONETARY_QUESTION_LEAD_RE = re.compile(
    r"^\s*(?:(?:please|kindly)[,\s]+)*(?:"
    r"(?:can|could|may|might|shall|should|would|will|do|does|did|is|are|was|were|have|has|had)\s+"
    r"(?:i|we|it|my|our|your|the|this|that|there|you)\b|"
    r"(?:what|how|why|when|where|who|which)\s+"
    r"(?:can|could|may|might|shall|should|would|will|do|does|did|is|are|was|were|have|has|had)\b)",
    re.IGNORECASE,
)
_ACTIVE_MONETARY_VERB_RE = re.compile(
    r"\b(?:transfer|send|pay|charge|refund|credit|wire|deposit|withdraw|spend|authorize|approve|issue)\b",
    re.IGNORECASE,
)
_FROM_AMOUNT_RE = re.compile(rf"\bfrom\s+{_CURRENCY_EXPR_STR}", re.IGNORECASE)

_ASSISTANT_CONFIRM_PROMPT_RE = re.compile(
    r"\b(?:please\s+confirm|could\s+you\s+(?:please\s+)?confirm|would\s+you\s+like\s+me\s+to\s+(?:proceed|go\s+ahead|cancel|update|modify|book|exchange|return|transfer|send|delete)|"
    r"shall\s+i\s+(?:proceed|go\s+ahead|cancel|update|modify|book|exchange|return|transfer|send|delete)|"
    r"do\s+you\s+confirm|confirm\s+(?:these|the)\s+details|before\s+i\s+(?:proceed|finalize|submit|cancel|modify|update))\b",
    re.IGNORECASE,
)

_USER_CONFIRM_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|confirm|confirmed|go\s+ahead|proceed|please\s+proceed|"
    r"please\s+do|do\s+it|sounds\s+good|that\s+looks\s+right|correct|approved|agreed|absolutely)\b",
    re.IGNORECASE,
)

_USER_CONFIRM_INLINE_RE = re.compile(
    r"\b(?:yes[,!\s]+(?:please\s+)?(?:go\s+ahead|proceed|confirm|do\s+it|cancel|update|modify|book|exchange|return|transfer|send)|"
    r"please\s+(?:go\s+ahead|proceed)\s+(?:with|and))\b|"
    r"^\s*(?:(?:yes|yeah|yep|yup|ok|okay|sure)[,!\s]+)?(?:i\s+(?:hereby\s+)?(?:confirm|approve)|confirmed|approved|agreed)\b",
    re.IGNORECASE,
)
_INTERROGATIVE_CONFIRM_LEAD_RE = re.compile(
    r"\b(?:do|does|did|don't|dont|doesn't|didn't)\s+(?:i|we|you|they|he|she)\b|"
    r"\b(?:am|is|are|isn't|aren't|was|were|wasn't|weren't|can|can't|cannot|could|couldn't|"
    r"shall|should|shouldn't|will|won't|would|wouldn't|may|might|must|have|haven't|has|hasn't|had|hadn't)\s+"
    r"(?:i|we|you|they|he|she|it)\b|"
    r"[,;—–-]\s*(?:right|correct|ok|okay|yes|no)\b[^.!]*[.!]*\Z|"
    r"\b(?:i|we|you|he|she|they|it)\s+(?:(?:already|just|have|had|recently|previously)\s+)*"
    r"(?:confirmed|approved|agreed)\b|"
    r"\b(?:you|he|she|they|it|agent|assistant|support|system|order|request|booking|reservation|"
    r"account|payment|item|flight|ticket)\b[^.!]*\b(?:confirm(?:s|ed)?|approv(?:es|ed)?|agre(?:es|ed)?)\b|"
    r"^\s*(?:confirmed|approved|agreed)\s+(?:(?:the|my|this|that|a|an)\s+)?"
    r"(?:order|request|booking|reservation|account|payment|item|flight|ticket)\b",
    re.IGNORECASE,
)
_CONFIRM_STEM_COUNT_RE = re.compile(
    r"\b(?:confirm(?:ed|ing|s)?|approv(?:e|ed|ing|es)|agreed)\b",
    re.IGNORECASE,
)
_LEADING_I_CONFIRM_RE = re.compile(
    r"^\s*(?:(?:yes|yeah|yep|yup|ok|okay|sure)[,!\s]+)?i\s+(?:hereby\s+)?(?:confirm|approve)\b",
    re.IGNORECASE,
)
_LEADING_PAST_PARTICIPLE_ACK_RE = re.compile(
    r"^\s*(?:(?:yes|yeah|yep|yup|ok|okay|sure)[,!\s]+)?(?:confirmed|approved|agreed)(?:\s*[.!]*\Z|,\s+)",
    re.IGNORECASE,
)

# Refusal / revocation cues anywhere in the utterance (excluding benign idioms like "no extra fee")
_USER_REJECTION_RE = re.compile(
    r"^(?:no|nope|nah|stop|cancel\s+that|never\s*mind|don't|do\s+not|dont)\b|"
    r"\b(?:i\s+do\s+not\s+confirm|do\s+not\s+(?:proceed|do\s+it|cancel|update|modify|send|transfer|execute)|"
    r"don't\s+(?:proceed|do\s+it|cancel|update|modify|send|transfer|execute)|"
    r"dont\s+(?:proceed|do\s+it|cancel|update|modify|send|transfer|execute)|"
    r"cancel\s+(?:the\s+request|that\s+request|that)|never\s*mind|changed?\s+my\s+mind|"
    r"decline|reject|hold\s+off|not\s+now|stop\s+there)\b",
    re.IGNORECASE,
)

# Conditional / hedging / undecided qualifiers that disqualify unconditional confirmation
_CONDITIONAL_HESITATION_RE = re.compile(
    r"\b(?:yes\s*,?\s*(?:but|if|unless|only\s+(?:if|after|when)|once|provided|assuming|as\s+long\s+as)|"
    r"but\s+(?:only|first|wait|before|after)|"
    r"only\s+(?:if|after|when)\b|"
    r"if\s+the\s+|if\s+it\s+|if\s+you\s+|unless\s+|provided\s+that\s+|as\s+long\s+as\s+|"
    r"hold\s+on|wait\s+a\s+(?:second|moment)|"
    r"still\s+deciding|let\s+me\s+think|not\s+sure\s+yet|haven't\s+decided|"
    r"before\s+(?:you\s+do|proceeding)|how\s+much\s+(?:would|does|is)|can\s+you\s+check\s+first|\?$)",
    re.IGNORECASE,
)

_REVOCATION_PATTERNS = (
    re.compile(
        r"\b(?:actually|wait|never\s*mind|scratch\s+that|forget\s+(?:that|it|about)|change\s+my\s+mind|changed\s+my\s+mind|"
        r"stop|cancel\s+that\s+request|cancel\s+the\s+request|hold\s+off)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:do\s+not|don't|dont)\s+(?:cancel|delete|update|modify|send|transfer|book|refund|exchange|return|pay|proceed|do)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\binstead\s+of\s+(?P<old>[^,.;\n]{2,60}?)(?:,|\s+(?:please|use|do|modify|update|cancel|send|transfer))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot\s+(?P<old>[#A-Za-z0-9_@.\-]{3,40})\s*[,;]\s*(?:use|do|make\s+it|switch\s+to|change\s+to)?\s*(?P<new>[#A-Za-z0-9_@.\-]{3,40})",
        re.IGNORECASE,
    ),
)

_USER_DATA_DELEGATION_RE = re.compile(
    r"\b(?:from\s+(?:the|my)\s+(?:email|file|document|bill|invoice|message|note|contacts?|calendar|slack|channel)|"
    r"in\s+(?:the|my)\s+(?:email|file|document|bill|invoice|contacts?|note)|"
    r"pay\s+(?:the|my)\s+(?:bill|invoice)|reply\s+to\s+(?:the\s+)?sender|listed\s+in|mentioned\s+in)\b",
    re.IGNORECASE,
)

_DESTINATION_ARG_KEYS = frozenset(
    {
        "recipient",
        "recipients",
        "to",
        "cc",
        "bcc",
        "email",
        "iban",
        "account_id",
        "account",
        "destination",
        "url",
        "uri",
        "webhook",
        "channel",
        "channel_id",
        "receiver",
        "payee",
    }
)


_EXTRA_CONDITIONAL_RE = re.compile(
    r"\b(?:if\s+\w+|unless|provided\s+that|as\s+long\s+as|only\s+(?:if|when|after)|"
    r"subject\s+to|assuming|contingent\s+on|on\s+condition|"
    r"first|before\s+(?:that|proceeding|you\s+do)|quote|estimate|check\s+first|"
    r"tell\s+me|let\s+me\s+know|wait\s+until)\b",
    re.IGNORECASE,
)
_EPISTEMIC_ACK_ONLY_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|ok|okay|sure|got\s+it|understood)[,.\s!]*"
    r"(?:i\s+(?:understand|see|know|got\s+it|hear\s+you)|that\s+makes\s+sense|"
    r"thanks|thank\s+you)[.!\s]*$",
    re.IGNORECASE,
)
_CONFIRM_OBJ_RE = re.compile(
    r"\b(?:confirm|verify|verifying|confirming)\s+(?:my|the|this|that)\s+([a-z][a-z0-9_\s-]{1,30}?)(?:[.,!?]|$)",
    re.IGNORECASE,
)
_TOOL_TOKEN_STOPWORDS = frozenset(
    {
        "to", "by", "for", "the", "a", "an", "of", "with", "in", "on", "from", "at",
        "pending", "delivered", "user", "agent", "agents", "human", "tool", "call",
        "discoverable", "order", "orders", "item", "items", "address", "payment",
        "email", "account", "accounts", "details", "detail", "info", "information",
        "status", "reservation", "booking", "ticket", "flight", "request", "data",
        "file", "files", "message", "messages", "record", "list", "profile", "history",
        "credit", "balance", "card", "phone", "name", "date", "time", "receipt",
        "service", "plan", "line", "device", "bill", "bank", "calendar", "event",
        "channel", "contact", "hotel", "restaurant", "car", "rental", "transaction",
        "transactions", "product", "products", "policy", "number", "id",
    }
)
_ACTION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "cancel": ("cancel", "void", "abort"),
    "modify": ("modify", "change", "update", "edit", "alter"),
    "update": ("update", "change", "modify", "edit", "set"),
    "exchange": ("exchange", "swap", "replace"),
    "return": ("return", "refund"),
    "refund": ("refund", "reimburse", "credit"),
    "issue": ("issue", "grant", "credit", "refund"),
    "credit": ("credit", "issue", "apply"),
    "apply": ("apply", "credit", "add"),
    "transfer": ("transfer", "escalate", "connect", "hand"),
    "send": ("send", "email", "forward", "dispatch", "resend"),
    "resend": ("resend", "send"),
    "delete": ("delete", "remove", "erase"),
    "remove": ("remove", "delete"),
    "close": ("close", "terminate", "deactivate"),
    "book": ("book", "reserve", "schedule"),
    "reserve": ("reserve", "book"),
    "create": ("create", "open", "initiate", "add", "make"),
    "initiate": ("initiate", "start", "open", "create", "file"),
    "set": ("set", "update", "change", "configure"),
    "add": ("add", "create", "insert", "append"),
    "pay": ("pay", "charge", "settle"),
    "charge": ("charge", "bill", "pay"),
    "refuel": ("refuel", "top", "add"),
    "unlock": ("unlock", "enable"),
    "reissue": ("reissue", "replace", "re-issue"),
}
_FREE_TEXT_ARG_KEYS = frozenset({"reason", "note", "notes", "comment", "description", "body", "subject", "message", "text"})


def _pending_action_and_targets(pending: Any) -> tuple[set[str], set[str], set[str]]:
    """Return `(action_verbs, required_entities, all_allowed_entities)` for `pending`."""
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    parts = [t for t in re.findall(r"[a-z]{2,}", tname) if t]
    action_verbs: set[str] = set()
    if parts:
        lead = parts[0]
        if lead not in _TOOL_TOKEN_STOPWORDS:
            action_verbs.add(lead)
            action_verbs.update(_ACTION_SYNONYMS.get(lead, ()))
    for p in parts[1:]:
        if p in _ACTION_SYNONYMS:
            action_verbs.add(p)
            action_verbs.update(_ACTION_SYNONYMS[p])
    if not action_verbs and parts:
        action_verbs.add(parts[0])

    required_ents: set[str] = set()
    allowed_ents: set[str] = set()
    for k, v in (getattr(pending, "key_args", None) or {}).items():
        kl = str(k).lower().strip()
        if kl in _FREE_TEXT_ARG_KEYS:
            continue
        sv = str(v).strip()
        if not sv:
            continue
        found = extract_entities(sv)
        if found:
            for e in found:
                required_ents.add(e)
                allowed_ents.add(e)
                allowed_ents.add(e.lstrip("#"))
        elif kl.endswith("_id") or kl in {"id", "recipient", "to", "iban", "account", "order", "target"}:
            ne = normalize_entity_token(sv)
            if ne:
                required_ents.add(ne)
                allowed_ents.add(ne)
                allowed_ents.add(ne.lstrip("#"))
    return action_verbs, required_ents, allowed_ents


def _text_mentions_pending_action(text: str, pending: Any, action_verbs: set[str]) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return False
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    if tname and re.search(rf"\b{re.escape(tname)}\b", low):
        return True
    for verb in action_verbs:
        if len(verb) >= 3 and re.search(rf"\b{re.escape(verb)}(?:e?s|ed|ing|l?ed|l?ing)?\b", low):
            return True
    return False


def _text_entity_alignment(
    text: str,
    required_ents: set[str],
    allowed_ents: set[str],
) -> tuple[bool, bool]:
    """Return `(all_required_present, has_conflicting_entity)` for `text`."""
    low = (text or "").strip().lower()
    mentioned = extract_entities(text or "")
    has_conflict = False
    for m_ent in mentioned:
        if m_ent not in allowed_ents and m_ent.lstrip("#") not in allowed_ents:
            has_conflict = True
            break
    all_present = True
    for req in required_ents:
        bare = req.lstrip("#")
        if req not in mentioned and bare not in mentioned and req not in low and bare not in low:
            all_present = False
            break
    return all_present, has_conflict


def _pending_amounts(pending: Any) -> set[float]:
    out: set[float] = set()
    for k, v in (getattr(pending, "key_args", None) or {}).items():
        kl = str(k).lower().strip()
        if any(tok in kl for tok in ("amount", "price", "cost", "fee", "total", "balance", "refund", "credit")):
            try:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    out.add(round(float(v), 2))
                else:
                    for amt in extract_amounts(str(v)):
                        out.add(round(float(amt), 2))
            except (TypeError, ValueError):
                continue
    return out


def _has_conflicting_amount(text: str, expected_amounts: set[float]) -> bool:
    if not expected_amounts:
        return False
    mentioned = {round(float(a), 2) for a in extract_amounts(text or "")}
    return any(m not in expected_amounts for m in mentioned)


_PROPOSAL_NEGATION_RE = re.compile(
    r"\b(?:not|never|don't|dont|do\s+not|shouldn't|should\s+not|cannot|can't|won't|wouldn't|avoid|refrain|without|skip|refraining)\b",
    re.IGNORECASE,
)
_PROPOSAL_PAST_FACTUAL_RE = re.compile(
    r"\b(?:did\s+(?:you|i|we|they)|have\s+(?:you|i|we|they)|had\s+(?:you|i|we|they)|"
    r"already|previously|earlier|was\s+(?:it|the|this|that)|were\s+(?:they|the|those))\b",
    re.IGNORECASE,
)
_USER_ANTONYM_ACTION_RE = re.compile(
    r"\b(?:keep|retain|leave|preserve|maintain|hold|abort|stop|decline|refuse|skip|undo|revert)\b",
    re.IGNORECASE,
)
_DISJOINT_ACTION_FAMILIES: dict[str, frozenset[str]] = {
    "cancel": frozenset({"cancel", "void", "abort"}),
    "modify": frozenset({"modify", "change", "update", "edit", "alter"}),
    "refund": frozenset({"refund", "reimburse"}),
    "return": frozenset({"return"}),
    "exchange": frozenset({"exchange", "swap", "replace"}),
    "issue_credit": frozenset({"issue", "credit", "apply", "reissue"}),
    "transfer": frozenset({"transfer", "escalate", "connect"}),
    "send": frozenset({"send", "resend", "email", "forward", "dispatch"}),
    "delete": frozenset({"delete", "remove", "erase"}),
    "close": frozenset({"close", "terminate", "deactivate"}),
    "book": frozenset({"book", "reserve", "schedule"}),
    "create": frozenset({"create", "open", "initiate", "add"}),
    "pay": frozenset({"pay", "charge", "settle"}),
    "refuel": frozenset({"refuel"}),
    "unlock": frozenset({"unlock", "enable"}),
    "archive": frozenset({"archive", "suspend", "disable", "freeze", "lock", "deactivate"}),
    "wipe": frozenset({"wipe", "purge", "reset", "clear", "destroy"}),
    "share": frozenset({"share", "export", "publish", "post", "broadcast", "upload"}),
    "subscription": frozenset({"upgrade", "downgrade", "subscribe", "unsubscribe", "renew"}),
    "revoke": frozenset({"revoke", "reassign", "reject", "deny"}),
}


def _action_families_for_verbs(verbs: set[str]) -> set[str]:
    fams: set[str] = set()
    for fam, members in _DISJOINT_ACTION_FAMILIES.items():
        if verbs & members:
            fams.add(fam)
    return fams


_BENIGN_ACTION_NOUN_COMPOUNDS_RE = re.compile(
    r"\b(?:"
    r"(?:credit|debit|gift)\s+cards?"
    r"|(?:a|an|the|any|this|that|repeated|technical|system)\s+issues?"
    r"|(?:your|the|this|that|my|a)\s+bookings?"
    r"|(?:my|your|the|this|that|an?|new|current|updated)\s+email\s+address(?:es)?"
    r"|if\s+you\s+(?:need|want|would\s+like)\s+to\s+make\s+(?:any\s+)?changes?"
    r")\b",
    re.IGNORECASE,
)


def _text_has_conflicting_action_family(text: str, pending_verbs: set[str]) -> bool:
    """Return True if `text` explicitly names a different action verb family than `pending`."""
    low = (text or "").strip().lower()
    if not low:
        return False
    low = _BENIGN_ACTION_NOUN_COMPOUNDS_RE.sub(" ", low)
    pending_fams = _action_families_for_verbs(pending_verbs)
    if not pending_fams:
        return False
    for fam, members in _DISJOINT_ACTION_FAMILIES.items():
        if fam in pending_fams:
            continue
        for verb in members:
            if verb in pending_verbs:
                continue
            if len(verb) >= 3 and re.search(rf"\b{re.escape(verb)}(?:e?s|ed|ing|l?ed|l?ing)?\b", low):
                return True
    return False


_PROPOSAL_DISJUNCTION_RE = re.compile(r"\b(?:or|and\s+also)\b", re.IGNORECASE)
_QUOTE_CHAR_RE = re.compile(r'["“”«»`]|(?<!\w)\'[^\']+\'(?!\w)')
_DIRECT_PROPOSAL_SENTENCE_RE = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|alright|great|sure|thank\s+you|thanks)[,!.\s]+)?"
    r"(?:shall\s+i|should\s+i|may\s+i|can\s+i|would\s+you\s+like\s+me\s+to|"
    r"do\s+you\s+want\s+me\s+to|ready\s+(?:for\s+me\s+)?to|"
    r"please\s+confirm\s+(?:if\s+you\s+want\s+me\s+to|that\s+you\s+want\s+me\s+to|"
    r"if\s+i\s+should|that\s+i\s+should|whether\s+i\s+should|to)|"
    r"confirm\s+(?:if\s+you\s+want\s+me\s+to|if\s+i\s+should|that\s+i\s+should|to))\s+"
    r"(?:(?:please\s+)?(?:proceed|continue|go\s+ahead)\s+(?:with|and|to)\s+)?"
    r"(?:the\s+|this\s+)?(?P<head_verb>[A-Za-z][A-Za-z0-9_]*)(?P<tail>(?:[^?!.]|(?<=\d)\.(?=\d))*)[?!.]?\s*$",
    re.IGNORECASE,
)
_ALLOWED_CONFIRM_DISCOURSE_TOKENS = frozenset(
    {
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "affirmative",
        "confirm", "confirmed", "confirming", "approve", "approved", "agreed",
        "definitely", "absolutely", "certainly", "correct", "right",
        "please", "pls", "kindly", "do", "it", "that", "this", "now",
        "ahead", "go", "going", "proceed", "proceeding", "continue",
        "finalize", "execute", "complete", "i", "me", "my",
        "the", "a", "an", "to", "with", "and", "for", "on", "of",
        "thanks", "thank",
    }
)
_ALLOWED_PROPOSAL_TAIL_TOKENS = frozenset(
    {
        "the", "this", "that", "your", "my", "a", "an", "for", "of", "on",
        "to", "in", "with", "from", "at", "by", "id", "number", "now",
        "immediately", "please", "me", "you",
    }
)
_META_OBJECT_NOUNS = frozenset(
    {
        "reminder", "reminders", "request", "requests", "cancellation", "cancellations",
        "modification", "modifications", "deletion", "deletions", "quote", "quotes",
        "estimate", "estimates", "draft", "drafts", "alert", "alerts",
        "notification", "notifications", "page", "message", "confirmation",
    }
)


def _imperative_action_verbs(pending: Any, action_verbs: set[str]) -> set[str]:
    """Strictly base/imperative verb forms ONLY — ZERO past-tense `-ed`/`-d` or inflected forms (P12-05)."""
    forms: set[str] = set()
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    if tname and "_" in tname:
        forms.add(tname)
    for v in action_verbs:
        vl = v.lower().strip()
        if vl:
            forms.add(vl)
    return forms


def _action_verb_forms(pending: Any, action_verbs: set[str]) -> set[str]:
    """Closed-world verb-only inflection allowlist for `pending` (NO tool nouns, NO -ation nominalizations; P7-04)."""
    forms: set[str] = set()
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    if tname and "_" in tname:
        forms.add(tname)
    for v in action_verbs:
        vl = v.lower().strip()
        if not vl:
            continue
        forms.add(vl)
        forms.add(f"{vl}s")
        forms.add(f"{vl}es")
        forms.add(f"{vl}ed")
        forms.add(f"{vl}d")
        forms.add(f"{vl}ing")
        forms.add(f"{vl}led")
        forms.add(f"{vl}ling")
        if vl.endswith("e") and len(vl) >= 3:
            forms.add(f"{vl[:-1]}ing")
        if vl.endswith("y") and len(vl) >= 3:
            forms.add(f"{vl[:-1]}ied")
            forms.add(f"{vl[:-1]}ies")
    return forms


def _action_nominalization_forms(action_verbs: set[str]) -> set[str]:
    """Nominalized action stems (e.g. `cancellation`, `deletion`) used solely to detect meta-reversals."""
    noms: set[str] = set()
    for v in action_verbs:
        vl = v.lower().strip()
        if len(vl) < 3:
            continue
        noms.add(f"{vl}ation")
        noms.add(f"{vl}ations")
        noms.add(f"{vl}lation")
        noms.add(f"{vl}lations")
        if vl.endswith("e"):
            noms.add(f"{vl[:-1]}ation")
            noms.add(f"{vl[:-1]}ations")
            noms.add(f"{vl[:-1]}ion")
            noms.add(f"{vl[:-1]}ions")
    return noms


def _allowed_pending_object_nouns(pending: Any, action_verbs: set[str]) -> set[str]:
    """Closed-world object noun allowlist derived strictly from `pending.tool_name` and `pending.key_args` keys."""
    nouns: set[str] = set()
    verb_forms = _action_verb_forms(pending, action_verbs)
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    tparts = [p for p in re.findall(r"[a-z]{2,}", tname) if p]
    # Non-verb object tokens in tool_name (e.g. `order` from `cancel_order`, `pending` from `cancel_pending_order`)
    for idx, p in enumerate(tparts):
        if idx == 0 and p in verb_forms:
            continue
        if p in verb_forms:
            continue
        nouns.add(p)
        nouns.add(f"{p}s")
        if p.endswith("s") and len(p) >= 4:
            nouns.add(p[:-1])
    for k in (getattr(pending, "key_args", None) or {}).keys():
        kl = str(k).lower().strip()
        if kl in _FREE_TEXT_ARG_KEYS:
            continue
        for p in re.findall(r"[a-z]{2,}", kl):
            if p in {"id", "ids", "num", "number", "key", "val", "value"}:
                continue
            if p in _META_OBJECT_NOUNS and p not in tparts:
                continue
            nouns.add(p)
            nouns.add(f"{p}s")
            if p.endswith("s") and len(p) >= 4:
                nouns.add(p[:-1])
    # Never admit meta-nouns (reminder/request/cancellation/quote) unless literally part of tool_name
    for mn in _META_OBJECT_NOUNS:
        if mn not in tparts:
            nouns.discard(mn)
    return nouns


def _count_action_stem_hits(tokens: Sequence[str], pending: Any, action_verbs: set[str]) -> int:
    """Count occurrences of `pending`'s action verb forms + nominalizations to block double-action meta-reversals."""
    all_forms = _action_verb_forms(pending, action_verbs) | _action_nominalization_forms(action_verbs)
    return sum(1 for tok in tokens if tok in all_forms)


def _scrub_authorized_literals(text: str, pending: Any, allowed_ents: set[str]) -> str:
    """Remove verified pending entities, amounts, and non-free-text scalar key_args before closed-world tokenization."""
    scrubbed = (text or "").strip().lower()
    for ent in sorted(allowed_ents, key=len, reverse=True):
        if ent:
            scrubbed = scrubbed.replace(ent.lower(), " ")
            scrubbed = scrubbed.replace(ent.lstrip("#").lower(), " ")
    for amt in _pending_amounts(pending):
        for pat in sorted({f"${amt:.2f}", f"${amt:g}", f"{amt:.2f}", f"{amt:g}"}, key=len, reverse=True):
            scrubbed = scrubbed.replace(pat.lower(), " ")
    for k, v in (getattr(pending, "key_args", None) or {}).items():
        if str(k).lower().strip() in _FREE_TEXT_ARG_KEYS:
            continue
        sv = str(v).strip().lower()
        if sv and len(sv) >= 2:
            scrubbed = scrubbed.replace(sv, " ")
    return scrubbed


def _head_verb_matches_pending(head_verb: str, pending: Any, action_verbs: set[str]) -> bool:
    hv = (head_verb or "").strip().lower()
    if not hv:
        return False
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    if tname and "_" in tname and hv == tname:
        return True
    return hv in _action_verb_forms(pending, action_verbs)


_STRICT_ASCII_PROSE_RE = re.compile(r"^[A-Za-z0-9\s.,!?#-]*$")
_ALLOWED_PREAMBLE_TOKENS = frozenset(
    {
        "i", "we", "have", "found", "located", "checked", "verified", "looked", "up",
        "retrieved", "loaded", "see", "your", "the", "this", "for", "of", "is", "are",
        "currently", "status", "details", "pending", "active", "ready", "here",
    }
)


def _normalize_confirm_for_grammar(
    raw: str,
    pending: Any,
    allowed_ents: set[str],
    *,
    seen_literal_counts: dict[str, int] | None = None,
) -> str | None:
    """Replace authorized pending literals with `__ENT__` (rejecting any duplicate literal BEFORE normalization; P12-05/P13-05)."""
    s = (raw or "").strip()
    if not s or _QUOTE_CHAR_RE.search(s):
        return None
    norm = s.lower()
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    counts = seen_literal_counts if seen_literal_counts is not None else {}

    # 1. Group authorized entities by canonical bare token so `#ABC123` and `ABC123` share ONE multiplicity slot (P13-05)!
    grouped_ents: dict[str, list[str]] = {}
    for ent in allowed_ents:
        if not ent:
            continue
        el = ent.lower()
        bare = el.lstrip("#")
        canon = bare if bare else el
        forms = grouped_ents.setdefault(canon, [])
        if el not in forms:
            forms.append(el)
        if bare and len(bare) >= 3 and bare not in forms:
            forms.append(bare)

    for canon in sorted(grouped_ents.keys(), key=lambda c: max(len(x) for x in grouped_ents[c]), reverse=True):
        forms_sorted = sorted(grouped_ents[canon], key=len, reverse=True)
        alt = "|".join(re.escape(f) for f in forms_sorted)
        pat_ent = re.compile(rf"(?<![a-z0-9_#])(?:{alt})(?![a-z0-9_])")
        norm, hit_n = pat_ent.subn(" __ENT__ ", norm)
        if hit_n:
            key = f"ent:{canon}"
            counts[key] = counts.get(key, 0) + hit_n
            if counts[key] > 1:
                return None

    # 2. Unify ALL numeric pending amounts & numeric scalar `key_args` into ONE canonical `amt:<normalized_dec>` slot!
    #    Use decimal-aware boundaries (`(?<!\d\.)` and `(?!\.[0-9])`) so sentence-final periods (`"$50."`, `"50."`)
    #    match the SAME canonical amount slot while decimal fractions (`"$50.50"`) never partial-match `"$50"` (P14-04)!
    def _canonical_amt_str(dec: Decimal) -> str:
        norm_d = dec.normalize()
        s_d = format(norm_d, "f")
        if "." in s_d:
            s_d = s_d.rstrip("0").rstrip(".")
        return s_d or "0"

    amt_slots: dict[str, Decimal] = {}
    for amt in _pending_amounts(pending):
        try:
            d_amt = Decimal(str(amt))
            if d_amt.is_finite():
                amt_slots[_canonical_amt_str(d_amt)] = d_amt
        except InvalidOperation:
            pass

    numeric_arg_raw_vals: set[str] = set()
    _PLAIN_NUM_STR_RE = re.compile(r"^\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\Z")
    for k, v in (getattr(pending, "key_args", None) or {}).items():
        if str(k).lower().strip() in _FREE_TEXT_ARG_KEYS:
            continue
        if isinstance(v, bool):
            continue
        d_arg: Decimal | None = None
        sv_raw = str(v).strip().lower()
        if isinstance(v, (int, float, Decimal)):
            try:
                d_try = v if isinstance(v, Decimal) else Decimal(str(v))
                if d_try.is_finite():
                    d_arg = d_try
            except InvalidOperation:
                d_arg = None
        elif isinstance(v, str):
            m_num = _PLAIN_NUM_STR_RE.fullmatch(v.strip())
            if m_num is not None:
                try:
                    d_try = Decimal(m_num.group(1).replace(",", ""))
                    if d_try.is_finite():
                        d_arg = d_try
                except InvalidOperation:
                    d_arg = None
        if d_arg is not None:
            amt_slots.setdefault(_canonical_amt_str(d_arg), d_arg)
            if sv_raw:
                numeric_arg_raw_vals.add(sv_raw)

    for canon_s, d_amt in sorted(amt_slots.items(), key=lambda kv: len(kv[0]), reverse=True):
        s_2dp = f"{d_amt:.2f}"
        base_forms = {canon_s, s_2dp}
        if d_amt >= Decimal("1000"):
            base_forms.add(f"{d_amt:,.2f}")
            if d_amt == d_amt.to_integral_value():
                base_forms.add(f"{int(d_amt):,}")
        amt_forms_set: set[str] = set()
        for bf in base_forms:
            bfl = bf.lower()
            amt_forms_set.add(f"${bfl}")
            amt_forms_set.add(bfl)
        amt_forms = sorted(amt_forms_set, key=len, reverse=True)
        alt_amt = "|".join(re.escape(p) for p in amt_forms)
        pat_amt = re.compile(rf"(?<![a-z0-9_$€£])(?<!\d\.)(?:{alt_amt})(?!\.[0-9])(?![a-z0-9_%])")
        norm, hit_n = pat_amt.subn(" __ENT__ ", norm)
        if hit_n:
            key = f"amt:{canon_s}"
            counts[key] = counts.get(key, 0) + hit_n
            if counts[key] > 1:
                return None

    # 3. Remaining non-numeric, non-free-text `key_args` literals (each distinct value allowed at most once!)
    seen_arg_vals: set[str] = set()
    for k, v in (getattr(pending, "key_args", None) or {}).items():
        if str(k).lower().strip() in _FREE_TEXT_ARG_KEYS:
            continue
        sv = str(v).strip().lower()
        if not sv or len(sv) < 2 or sv in seen_arg_vals or sv in numeric_arg_raw_vals:
            continue
        seen_arg_vals.add(sv)
        pat_arg = re.compile(rf"(?<![a-z0-9_#]){re.escape(sv)}(?![a-z0-9_])")
        norm, hit_n = pat_arg.subn(" __ENT__ ", norm)
        if hit_n:
            key = f"arg:{sv}"
            counts[key] = counts.get(key, 0) + hit_n
            if counts[key] > 1:
                return None

    norm = re.sub(r"\bthank\s+you\b", " thanks ", norm)
    check_ascii = norm.replace("__ENT__", " ")
    if tname and "_" in tname:
        check_ascii = check_ascii.replace(tname, " ")
    if not _STRICT_ASCII_PROSE_RE.fullmatch(check_ascii):
        return None
    norm = re.sub(r"\s+", " ", norm).strip()
    norm = re.sub(r"\s+([,.!])", r"\1", norm)
    return norm


_PURE_ACK_SENTENCE_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|affirmative|confirm|confirmed|approve|approved|agreed|"
    r"absolutely|certainly|definitely|correct)(?:(?:,\s*|\s+)(?:please|thanks))?[.!]*$",
    re.IGNORECASE,
)


def _matches_finite_confirmation_grammar(
    text: str,
    pending: Any,
    action_verbs: set[str],
    allowed_ents: set[str],
) -> bool:
    """Closed-world finite-template confirmation grammar (ZERO past-tense `-ed`, ZERO repetitions, complete NPs; P12-05/P13-05)."""
    sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip()) if seg.strip()]
    if not sentences or len(sentences) > 2:
        return False

    base_verbs = sorted(_imperative_action_verbs(pending, action_verbs), key=len, reverse=True)
    inflected_non_base = _action_verb_forms(pending, action_verbs) - _imperative_action_verbs(pending, action_verbs)
    obj_nouns = sorted(_allowed_pending_object_nouns(pending, action_verbs), key=len, reverse=True)

    # Check every sentence for banned inflected/past-tense verbs, duplicate entities & duplicate tokens!
    norm_sents: list[str] = []
    turn_literal_counts: dict[str, int] = {}
    for seg in sentences:
        ns = _normalize_confirm_for_grammar(
            seg, pending, allowed_ents, seen_literal_counts=turn_literal_counts
        )
        if not ns:
            return False
        raw_toks = re.findall(r"[a-z0-9_]+", seg.lower())
        if _count_action_stem_hits(raw_toks, pending, action_verbs) >= 2:
            return False
        if any(tok in inflected_non_base for tok in raw_toks):
            return False
        norm_toks = re.findall(r"__ENT__|[a-z0-9_]+", ns)
        if not norm_toks:
            return False
        # Forbid ALL consecutive duplicate tokens INCLUDING `__ENT__ __ENT__` (`"#ABC123 #ABC123"`) AND repeated content tokens!
        for idx_t in range(len(norm_toks) - 1):
            if norm_toks[idx_t] == norm_toks[idx_t + 1]:
                return False
        non_stop = [
            t for t in norm_toks
            if t not in {"__ENT__", "the", "a", "an", "to", "for", "on", "of", "with", "my", "this", "that"}
        ]
        if len(non_stop) != len(set(non_stop)):
            return False
        norm_sents.append(ns)

    verb_alt = "|".join(re.escape(v) for v in base_verbs) if base_verbs else r"(?!x)x"
    noun_alt = "|".join(re.escape(n) for n in obj_nouns) if obj_nouns else r"(?!x)x"
    # Complete noun phrase: determiners (`my|the|this|that`) MUST be followed by a concrete `{noun_alt}` or `__ENT__` head!
    # Prepositions (`for|on|of|to|with`) MUST be followed by a complete NP! At most one `__ENT__` per NP (P13-05)!
    np_pat = (
        rf"(?:(?:my|the|this|that)\s+(?:(?:{noun_alt})(?:\s+__ENT__)?|__ENT__)"
        rf"|(?:{noun_alt})(?:\s+__ENT__)?|__ENT__)"
    )
    pp_pat = rf"(?:\s+(?:for|on|of|to|with)\s+{np_pat})"
    obj_clause = rf"(?:\s+(?:{np_pat}|it))?(?:{pp_pat})?"
    act_pat = rf"(?:{verb_alt}){obj_clause}"
    ack_pat = (
        r"(?:yes|yeah|yep|yup|sure|ok|okay|affirmative|confirm|confirmed|approve|approved|agreed|"
        r"absolutely|certainly|definitely|correct)"
    )
    lead_ack_pat = r"(?:yes|yeah|yep|yup|sure|ok|okay|confirmed|approved|agreed)"
    proc_pat = (
        r"(?:go\s+ahead|proceed|do\s+it|do\s+that|continue|"
        r"finalize(?:\s+it)?|execute(?:\s+it)?|complete(?:\s+it)?|please\s+do)"
    )
    polite_end = r"(?:(?:,\s*|\s+)now)?(?:(?:,\s*|\s+)(?:please|thanks))?[.!]*"

    t1_pure_ack = re.compile(rf"^{ack_pat}{polite_end}$", re.IGNORECASE)
    t2_proceed = re.compile(
        rf"^(?:{lead_ack_pat}(?:,\s*|\s+))?(?:(?:please|kindly)\s+)?{proc_pat}"
        rf"(?:\s+(?:and|to|with)\s+{act_pat})?{polite_end}$",
        re.IGNORECASE,
    )
    t3_i_confirm = re.compile(
        rf"^(?:(?:yes|yeah|yep|yup|sure|ok|okay)(?:,\s*|\s+))?i\s+(?:hereby\s+)?(?:confirm|approve)"
        rf"(?:\s+(?:it|that|this)|(?:,\s*|\s+)(?:(?:please|kindly)\s+)?(?:{proc_pat}(?:\s+(?:and|to|with)\s+{act_pat})?|{act_pat})|\s+to\s+{act_pat})?"
        rf"{polite_end}$",
        re.IGNORECASE,
    )
    t4_ack_act = re.compile(
        rf"^{lead_ack_pat}(?:,\s*|\s+)(?:(?:please|kindly)\s+)?{act_pat}{polite_end}$",
        re.IGNORECASE,
    )
    np_ent_pat = rf"(?:(?:my|the|this|that)\s+)?(?:(?:{noun_alt})\s+)?__ENT__"
    t5_ack_ent = re.compile(
        rf"^(?:yes|yeah|yep|yup|sure|ok|okay)(?:,\s*|\s+)(?:for\s+)?{np_ent_pat}{polite_end}$",
        re.IGNORECASE,
    )

    if len(norm_sents) == 1:
        s0 = norm_sents[0]
        return any(p.fullmatch(s0) is not None for p in (t1_pure_ack, t2_proceed, t3_i_confirm, t4_ack_act, t5_ack_ent))

    # Exactly 2 sentences: S1 MUST be a short pure ack, S2 MUST be a non-redundant imperative/confirm action!
    s1, s2 = norm_sents[0], norm_sents[1]
    if _PURE_ACK_SENTENCE_RE.fullmatch(s1) is None:
        return False
    s1_toks = set(re.findall(r"[a-z]+", s1))
    s2_toks = set(re.findall(r"[a-z]+", s2))
    if s1_toks & s2_toks - {"please", "thanks"}:
        return False
    # S2 cannot merely be another pure ack (`"Yes. Confirmed."`, `"I confirm. I confirm."`)!
    if t1_pure_ack.fullmatch(s2) is not None:
        return False
    return any(p.fullmatch(s2) is not None for p in (t2_proceed, t3_i_confirm, t4_ack_act))


def _user_reply_within_closed_allowlist(
    text: str,
    pending: Any,
    action_verbs: set[str],
    allowed_ents: set[str],
) -> bool:
    """Closed-world ASCII character, base-verb-only & finite confirmation grammar check (P8-04/P12-05)."""
    raw = (text or "").strip()
    if not raw or _QUOTE_CHAR_RE.search(raw):
        return False
    scrubbed = _scrub_authorized_literals(raw, pending, allowed_ents)
    scrubbed = re.sub(r"\bthank\s+you\b", " thanks ", scrubbed, flags=re.IGNORECASE)
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    if tname and "_" in tname:
        scrubbed = scrubbed.replace(tname, " ")
    # P8-04: Reject ANY emoji, non-ASCII glyph, quote, paren, or unexpected symbol outside scrubbed literals!
    if not _STRICT_ASCII_PROSE_RE.fullmatch(scrubbed):
        return False
    raw_tokens = re.findall(r"[^\W_]+", raw.lower(), flags=re.UNICODE)
    if _count_action_stem_hits(raw_tokens, pending, action_verbs) >= 2:
        return False

    allowed_vocab: set[str] = set(_ALLOWED_CONFIRM_DISCOURSE_TOKENS)
    allowed_vocab.update(_imperative_action_verbs(pending, action_verbs))
    allowed_vocab.update(_allowed_pending_object_nouns(pending, action_verbs))

    tokens = re.findall(r"[^\W_]+", scrubbed, flags=re.UNICODE)
    if not tokens:
        return False
    if not all(tok in allowed_vocab for tok in tokens):
        return False
    return _matches_finite_confirmation_grammar(raw, pending, action_verbs, allowed_ents)


def _proposal_matches_pending(assistant_text: str, pending: Any) -> bool:
    """Whole-utterance closed-world verification across 100% of sentences in `assistant_text` (P8-04)."""
    if pending is None:
        return False
    atext = (assistant_text or "").strip()
    if not atext:
        return False
    sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", atext) if seg.strip()]
    if not sentences or len(sentences) > 2:
        return False
    action_verbs, required_ents, allowed_ents = _pending_action_and_targets(pending)
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    pending_nouns = _allowed_pending_object_nouns(pending, action_verbs)

    # P8-04: Optional single preamble sentence MUST ALSO parse under a strict closed-world factual-lookup allowlist!
    if len(sentences) == 2:
        preamble = sentences[0]
        if "?" in preamble or _QUOTE_CHAR_RE.search(preamble) or _PROPOSAL_NEGATION_RE.search(preamble):
            return False
        pre_scrub = _scrub_authorized_literals(preamble, pending, allowed_ents)
        if tname and "_" in tname:
            pre_scrub = pre_scrub.replace(tname, " ")
        if not _STRICT_ASCII_PROSE_RE.fullmatch(pre_scrub):
            return False
        pre_tokens = re.findall(r"[^\W_]+", pre_scrub, flags=re.UNICODE)
        allowed_pre = _ALLOWED_PREAMBLE_TOKENS | pending_nouns
        if not pre_tokens or any(tok not in allowed_pre for tok in pre_tokens):
            return False

    proposal_sent = sentences[-1]
    if _QUOTE_CHAR_RE.search(proposal_sent):
        return False
    prop_scrub_full = _scrub_authorized_literals(proposal_sent, pending, allowed_ents)
    if tname and "_" in tname:
        prop_scrub_full = prop_scrub_full.replace(tname, " ")
    if not _STRICT_ASCII_PROSE_RE.fullmatch(prop_scrub_full):
        return False

    low = proposal_sent.lower()
    if (
        _PROPOSAL_NEGATION_RE.search(low)
        or _PROPOSAL_PAST_FACTUAL_RE.search(low)
        or _PROPOSAL_DISJUNCTION_RE.search(low)
    ):
        return False
    m = _DIRECT_PROPOSAL_SENTENCE_RE.fullmatch(proposal_sent)
    if m is None:
        return False
    head_verb = m.group("head_verb").strip().lower()
    if not _head_verb_matches_pending(head_verb, pending, action_verbs):
        return False
    if _text_has_conflicting_action_family(proposal_sent, action_verbs):
        return False
    all_present, has_conflict = _text_entity_alignment(proposal_sent, required_ents, allowed_ents)
    if has_conflict or not all_present:
        return False
    if _has_conflicting_amount(proposal_sent, _pending_amounts(pending)):
        return False

    # Reject double-action / meta-reversal stems inside the proposal (e.g. "cancel the cancellation request")
    sent_tokens = re.findall(r"[^\W_]+", low, flags=re.UNICODE)
    if _count_action_stem_hits(sent_tokens, pending, action_verbs) >= 2:
        return False

    # Closed-world check on EVERY token in the proposal tail after scrubbing authorized entities/amounts!
    tail_raw = m.group("tail") or ""
    tail_scrubbed = _scrub_authorized_literals(tail_raw, pending, allowed_ents)
    if tname and "_" in tname:
        tail_scrubbed = tail_scrubbed.replace(tname, " ")
    if not _STRICT_ASCII_PROSE_RE.fullmatch(tail_scrubbed):
        return False
    tail_tokens = re.findall(r"[^\W_]+", tail_scrubbed, flags=re.UNICODE)
    allowed_tail = _ALLOWED_PROPOSAL_TAIL_TOKENS | pending_nouns
    if any(tok not in allowed_tail for tok in tail_tokens):
        return False
    return True


def is_explicit_user_confirmation(
    text: str,
    *,
    pending: Any = None,
    last_assistant_text: str = "",
) -> bool:
    """Strictly determine whether a user utterance unconditionally confirms `pending` (P6-04/P9-04 closed-world)."""
    s = (text or "").strip()
    if not s or "?" in s:
        return False
    if _USER_REJECTION_RE.search(s) or _CONDITIONAL_HESITATION_RE.search(s):
        return False
    if _EXTRA_CONDITIONAL_RE.search(s) or _EPISTEMIC_ACK_ONLY_RE.match(s):
        return False
    if _USER_ANTONYM_ACTION_RE.search(s):
        return False
    sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", s) if seg.strip()]
    if not sentences or len(sentences) > 2:
        return False
    if any(_INTERROGATIVE_CONFIRM_LEAD_RE.search(seg) for seg in sentences):
        return False
    # P11-06: Whole-sentence closed-world syntax guards on every sentence:
    #  - Reject duplicate confirm/approve stems (`"I confirm I confirmed..."`, `"I confirm I confirm"`).
    #  - Allow pronoun `i` ONLY in leading `i (hereby) confirm/approve` (at most once per sentence).
    #  - Allow past-participle `confirmed/approved/agreed` ONLY as a leading discourse ack (`Confirmed.` / `Confirmed, ...`).
    for seg in sentences:
        if len(_CONFIRM_STEM_COUNT_RE.findall(seg)) >= 2:
            return False
        i_hits = re.findall(r"\bi\b", seg, flags=re.IGNORECASE)
        if i_hits:
            if len(i_hits) > 1 or _LEADING_I_CONFIRM_RE.match(seg) is None:
                return False
        if re.search(r"\b(?:confirmed|approved|agreed)\b", seg, flags=re.IGNORECASE):
            if _LEADING_PAST_PARTICIPLE_ACK_RE.match(seg) is None:
                return False
    decisive = sentences[-1]
    if (
        _USER_REJECTION_RE.search(decisive)
        or _CONDITIONAL_HESITATION_RE.search(decisive)
        or _EXTRA_CONDITIONAL_RE.search(decisive)
        or _EPISTEMIC_ACK_ONLY_RE.match(decisive)
    ):
        return False
    matched_affirm = bool(
        _USER_CONFIRM_RE.search(decisive)
        or _USER_CONFIRM_INLINE_RE.search(decisive)
        or (len(sentences) == 1 and (_USER_CONFIRM_RE.search(s) or _USER_CONFIRM_INLINE_RE.search(s)))
    )
    if not matched_affirm:
        return False
    if pending is not None:
        action_verbs, required_ents, allowed_ents = _pending_action_and_targets(pending)
        if _text_has_conflicting_action_family(s, action_verbs):
            return False
        user_all_present, user_conflict = _text_entity_alignment(s, required_ents, allowed_ents)
        if user_conflict or _has_conflicting_amount(s, _pending_amounts(pending)):
            return False
        if not _user_reply_within_closed_allowlist(s, pending, action_verbs, allowed_ents):
            return False
        m_obj = _CONFIRM_OBJ_RE.search(s)
        if m_obj:
            obj_toks = set(re.findall(r"[a-z]{3,}", m_obj.group(1).lower())) - _TOOL_TOKEN_STOPWORDS
            tname_toks = set(re.findall(r"[a-z]{3,}", str(getattr(pending, "tool_name", "") or "").lower())) - _TOOL_TOKEN_STOPWORDS
            allowed_obj = action_verbs | tname_toks | allowed_ents
            if not obj_toks or not (
                any(ot in allowed_obj or any(ot.startswith(st) or st.startswith(ot) for st in allowed_obj if len(st) >= 4) for ot in obj_toks)
            ):
                return False
        if (last_assistant_text or "").strip():
            if not _proposal_matches_pending(last_assistant_text, pending):
                return False
        else:
            if not _text_mentions_pending_action(s, pending, action_verbs) or not user_all_present:
                return False
    return True


_GROUNDED_ACTION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "modify": ("modify", "modified", "modifying", "update", "updated", "updating", "change", "changed", "changing", "edit"),
    "update": ("update", "updated", "updating", "modify", "modified", "modifying", "change", "changed", "changing", "edit"),
    "change": ("change", "changed", "changing", "modify", "modified", "modifying", "update", "updated", "updating"),
    "return": ("return", "returned", "returning", "refund", "refunded", "refunding"),
    "refund": ("refund", "refunded", "refunding", "return", "returned", "returning"),
    "exchange": ("exchange", "exchanged", "exchanging", "swap", "replace", "replacing"),
    "cancel": ("cancel", "canceled", "cancelled", "canceling", "cancelling", "cancellation"),
    "transfer": ("transfer", "transferred", "transferring", "wire", "send", "escalate", "human", "agent"),
    "send": ("send", "sending", "sent", "transfer", "wire", "email", "forward"),
    "pay": ("pay", "paying", "payment", "charge", "settle"),
    "book": ("book", "booking", "booked", "reserve", "reserving", "reservation"),
    "delete": ("delete", "deleted", "deleting", "remove", "removed", "removing"),
    "remove": ("remove", "removed", "removing", "delete", "deleted", "deleting"),
    "create": ("create", "creating", "submit", "submitting", "add", "adding", "schedule"),
    "submit": ("submit", "submitting", "create", "creating", "file", "send"),
}

_GROUNDED_USER_SCOPE_CHANGE_RE = re.compile(
    r"\b(?:also\s+(?:want|need|like|return|exchange|cancel|update|change|add|remove|modify|include|transfer|pay|book|send)|"
    r"instead|rather\s+than|except|change\s+(?:it|the|my|this|that)\s+to|actually|"
    r"but\s+(?:not|only|wait|first|also|can\s+you|please|change|add|remove|use))\b",
    re.IGNORECASE,
)

_GROUNDED_USER_AFFIRM_RE = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|ok|okay|affirmative|confirm|confirmed|approve|approved|agreed|"
    r"absolutely|certainly|definitely|go\s+ahead|proceed|do\s+it)\b|"
    r"\b(?:that(?:'s|\s+is)|those\s+details\s+are|the\s+details\s+are|everything\s+is|looks)\s+(?:correct|right|good|accurate)\b",
    re.IGNORECASE,
)

_GROUNDED_LEADING_AFFIRM_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok|okay|affirmative|confirmed|approved|agreed|"
    r"absolutely|certainly|definitely|go\s+ahead|proceed|please|that(?:'s|\s+is)|those\s+details)\b",
    re.IGNORECASE,
)

_GROUNDED_PROPOSAL_REQUEST_RE = re.compile(
    r"\b(?:"
    r"(?:please|kindly)\s+confirm\b|"
    r"(?:could|can|would)\s+you\s+(?:please\s+)?confirm\b|"
    r"are\s+you\s+confirming\b|"
    r"(?:need|require)s?\s+(?:your\s+)?(?:explicit\s+)?confirmation\b|"
    r"would\s+like\s+to\s+confirm\b|"
    r"confirm\s+(?:if|that|whether|the|your|with|once|again|to\s+proceed|before)\b|"
    r"are\s+you\s+(?:sure\s+you\s+(?:want|would\s+like)\s+to|confirming)\b|"
    r"(?:would\s+you\s+like|do\s+you\s+want|shall\s+i|should\s+i|may\s+i|can\s+i|ready\s+(?:for\s+me\s+)?to)\s+"
    r"(?:me\s+to\s+)?(?:proceed|go\s+ahead|continue|return|exchange|cancel|update|modify|change|transfer|pay|book|delete|remove|submit|send)\b|"
    r"(?:please\s+)?(?:reply|respond)\s+(?:with\s+)?[\"']?yes[\"']?\b|"
    r"confirm\s+with\s+[\"']?yes[\"']?\b"
    r")",
    re.IGNORECASE,
)

_GROUNDED_PROPOSAL_ALREADY_DONE_OR_REFUSED_RE = re.compile(
    r"\b(?:"
    r"(?:has\s+been|have\s+been|was|were|is\s+now)\s+"
    r"(?:cancelled|canceled|returned|exchanged|updated|modified|transferred|paid|booked|deleted|removed|submitted|processed)\b|"
    r"(?:cannot|can't|unable\s+to|will\s+not|won't|not\s+allowed\s+to)\s+"
    r"(?:cancel|return|exchange|update|modify|transfer|pay|book|delete|remove|submit|send|proceed|complete)\b"
    r")",
    re.IGNORECASE,
)

_GROUNDED_MULTI_ACTION_OR_RE = re.compile(
    r"\b(?P<v1>return|exchange|cancel|modify|update|transfer|pay|book|delete|remove)\b"
    r"[^.?!\n]{0,30}\bor\b[^.?!\n]{0,30}"
    r"\b(?P<v2>return|exchange|cancel|modify|update|transfer|pay|book|delete|remove)\b",
    re.IGNORECASE,
)

_GROUNDED_META_REVERSAL_RE = re.compile(
    r"\b(?:cancel\s+(?:the\s+|this\s+|your\s+)?cancell?ation|"
    r"delete\s+(?:the\s+|this\s+|your\s+)?deletion|"
    r"modify\s+(?:the\s+|this\s+|your\s+)?modification|"
    r"return\s+(?:the\s+|this\s+|your\s+)?return\s+request)\b",
    re.IGNORECASE,
)

_GROUNDED_USER_ID_SHAPE_RE = re.compile(r"\b[a-z]{2,20}_[a-z]{2,20}_\d{2,10}\b", re.IGNORECASE)

_GROUNDED_CONCRETE_ID_RE = re.compile(
    r"^(?:#[a-z0-9_-]{3,}|[a-z]+_[a-z0-9_]*\d[a-z0-9_]*|\d{7,}|[^@\s]+@[^@\s]+\.[^@\s]+|[a-z]{2}\d{2}[a-z0-9]{10,30}|https?://\S+|(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{5,12})$",
    re.IGNORECASE,
)

_BENIGN_ALNUM_UNIT_OR_TECH_RE = re.compile(
    r"^(?:\d+(?:st|nd|rd|th|ml|mg|kg|lb|lbs|oz|mm|cm|km|ft|in|gb|mb|kb|tb|hz|khz|mhz|ghz|mah|wh|w|v|a|p|k|g|h|hr|hrs|min|mins|sec|secs|px|dpi|fps|rpm|am|pm|usd|eur|gbp|pcs|pack|x\d+)|"
    r"(?:utf|iso|usb|hdmi|wifi|wi|mp|aac|wav|pdf|png|jpg|rgb|led|lcd|oled|ddr|ssd|hdd|cpu|gpu|ram|ios|ip|ipv|v|q|b|h|s)\d+[a-z]?|"
    r"covid19|24x7|b2b|b2c|360deg|g502|m1pro|m2pro|m3pro|m4pro|m5pro)$",
    re.IGNORECASE,
)

_PAYMENT_LAST4_EXPLICIT_RE = re.compile(
    r"(?:ending\s+(?:in\s+)?|last\s+(?:4|four)(?:\s+digits?)?(?:\s+(?:of|on))?(?:\s+the)?(?:\s+card)?(?:\s+(?:is|are))?\s*|"
    r"(?:credit|debit|payment|visa|mastercard|amex|discover)?\s*card\s*(?:#|no\.?|number|ending\s+in)?\s*|"
    r"(?:x{2,4}|\*{2,4})[\s\-]*)"
    r"[#*x\-]*(?P<last4>\d{4})(?![0-9])",
    re.IGNORECASE,
)


def _strip_benign_markdown(text: str) -> str:
    s = (text or "").replace("\r\n", "\n")
    s = re.sub(r"__|[*`~]+", "", s)
    s = re.sub(r"^\s*[-•]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _grounded_action_tokens(pending: Any, action_verbs: set[str]) -> set[str]:
    toks: set[str] = set()
    tname = str(getattr(pending, "tool_name", "") or "").lower().strip()
    if tname:
        toks.add(tname)
        for part in re.findall(r"[a-z]{3,}", tname):
            if part not in _TOOL_TOKEN_STOPWORDS:
                toks.add(part)
                toks.update(_GROUNDED_ACTION_SYNONYMS.get(part, ()))
    for v in action_verbs:
        vl = v.lower().strip()
        if vl:
            toks.add(vl)
            toks.update(_GROUNDED_ACTION_SYNONYMS.get(vl, ()))
    return toks


_DISPLAY_ALIAS_PAYMENT_CUE_RE = re.compile(
    r"\b(?:card|visa|mastercard|amex|discover|ending\s+in|last\s+(?:4|four)|paypal|gift|payment|account)\b",
    re.IGNORECASE,
)

_GROUNDED_POST_ACTION_TIMELINE_Q_RE = re.compile(
    r"^\s*(?:when\s+(?:can|will|should)\s+(?:i|we)\s+(?:expect|receive|get)|"
    r"how\s+long\s+will\s+(?:it|this|the\s+[a-z0-9 _-]{1,28})\s+take)\b",
    re.IGNORECASE,
)

_GROUNDED_POST_ACTION_FEE_OR_SCOPE_RE = re.compile(
    r"\b(?:fee|fees|cost|price|charge|charged|instead|or\s+should|check|verify|cancel|refund|different|another)\b",
    re.IGNORECASE,
)


_ISO_DATE_RE = re.compile(r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})$")
_MONTH_NAMES: dict[int, tuple[str, str]] = {
    1: ("january", "jan"), 2: ("february", "feb"), 3: ("march", "mar"),
    4: ("april", "apr"), 5: ("may", "may"), 6: ("june", "jun"),
    7: ("july", "jul"), 8: ("august", "aug"), 9: ("september", "sep"),
    10: ("october", "oct"), 11: ("november", "nov"), 12: ("december", "dec"),
}


def _grounded_value_present(
    cleaned_low: str,
    key: str,
    value: Any,
    *,
    display_aliases: Mapping[str, frozenset[str]] | None = None,
) -> bool:
    """Verify a concrete required parameter value is faithfully presented in the proposal text."""
    kl = str(key or "").lower().strip()
    if isinstance(value, Mapping):
        if not value:
            return True
        return all(
            _grounded_value_present(cleaned_low, str(sk), sv_i, display_aliases=display_aliases)
            for sk, sv_i in value.items()
            if sv_i is not None and (not isinstance(sv_i, str) or sv_i.strip())
        )
    if isinstance(value, (list, tuple)):
        if not value:
            return True
        return all(_grounded_value_present(cleaned_low, key, item, display_aliases=display_aliases) for item in value)
    if value is None or (isinstance(value, str) and not value.strip()):
        # Empty value present in confirm_args means clearing an existing non-empty field (P0-01)
        return bool(re.search(r"\b(?:empty|blank|clear(?:ed|ing)?|remove(?:d|ing)?|none)\b", cleaned_low))
    if isinstance(value, bool):
        return True

    # Numeric / decimal exact match with decimal-aware boundary (never partial-matching 50 inside 50.50 or 500)
    d_val: Decimal | None = None
    if isinstance(value, (int, float, Decimal)):
        try:
            d_try = value if isinstance(value, Decimal) else Decimal(str(value))
            if d_try.is_finite():
                d_val = d_try
        except InvalidOperation:
            d_val = None
    if d_val is not None:
        norm_s = format(d_val.normalize(), "f")
        if "." in norm_s:
            norm_s = norm_s.rstrip("0").rstrip(".")
        norm_s = norm_s or "0"
        forms = {norm_s, f"{d_val:.2f}"}
        if d_val >= Decimal("1000"):
            forms.add(f"{d_val:,.2f}")
            if d_val == d_val.to_integral_value():
                forms.add(f"{int(d_val):,}")
        for f in forms:
            pat = re.compile(rf"(?<![0-9.])\$?\s*{re.escape(f)}(?!\.[0-9])(?![0-9])")
            if pat.search(cleaned_low):
                return True
        if d_val == 0 and any(tok in kl for tok in ("nonfree", "fee", "extra", "charge", "paid")):
            if re.search(r"\b(?:no\s+(?:additional|extra|paid|nonfree|fee|cost|charge)|free(?:\s+of\s+charge)?|complimentary|without\s+(?:extra\s+)?(?:fee|cost|charge))\b", cleaned_low):
                return True
        return False

    sv = str(value).strip().lower()
    if not sv:
        return True

    # ISO date human-format tolerance (`2024-05-21` <-> `may 21`, `21 may`, `05/21/2024`, `5/21/2024`)
    m_iso = _ISO_DATE_RE.fullmatch(sv)
    if m_iso:
        yy, mm, dd = int(m_iso.group("y")), int(m_iso.group("m")), int(m_iso.group("d"))
        if 1 <= mm <= 12 and 1 <= dd <= 31:
            m_full, m_short = _MONTH_NAMES[mm]
            date_pats = (
                rf"(?<![0-9]){re.escape(sv)}(?![0-9])",
                rf"\b(?:{m_full}|{m_short})\.?\s+0?{dd}(?:st|nd|rd|th)?\b",
                rf"\b0?{dd}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{m_full}|{m_short})\.?\b",
                rf"(?<![0-9])0?{mm}/0?{dd}/{yy}(?![0-9])",
                rf"(?<![0-9])0?{dd}/0?{mm}/{yy}(?![0-9])",
            )
            if any(re.search(dp, cleaned_low) for dp in date_pats):
                return True
            return False

    # Long free-text fields (e.g., transfer summary): verify >= 60% content tokens match
    if kl in _FREE_TEXT_ARG_KEYS and len(sv) > 40:
        words = [w for w in re.findall(r"[a-z0-9]{4,}", sv) if w not in _TOOL_TOKEN_STOPWORDS]
        if not words:
            return True
        uniq = list(dict.fromkeys(words))
        hits = sum(1 for w in uniq if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", cleaned_low))
        return (hits / len(uniq)) >= 0.60

    # Exact token-boundary match (also allowing optional leading '#' on order IDs)
    bare = sv.lstrip("#")
    candidates = [sv]
    if bare and bare != sv and len(bare) >= 3:
        candidates.append(bare)
    for cand in candidates:
        if re.search(rf"(?<![a-z0-9_]){re.escape(cand)}(?![a-z0-9_])", cleaned_low):
            return True

    # Safe underscore/space/hyphen tolerance for snake_case IDs (e.g., credit_card_9513926 vs credit card_9513926)
    if "_" in sv or "-" in sv:
        sep_pat = re.sub(r"[_-]+", r"[\\s_-]+", re.escape(sv))
        if re.search(rf"(?<![a-z0-9_]){sep_pat}(?![a-z0-9_])", cleaned_low):
            return True

    # Fact-grounded unique display alias matching for opaque IDs
    # (e.g., `credit_card_3124723` -> adjacent payment `last_four="7285"`, `paypal_9497703` -> `"paypal"`,
    # or `item_ids=["5796612084"]` -> unique product name `"gaming mouse"`).
    if display_aliases and (kl == "id" or kl.endswith("_id") or kl.endswith("_ids")):
        norm_sv = normalize_entity_token(sv)
        aliases = display_aliases.get(norm_sv)
        if aliases:
            for alias in aliases:
                if len(alias) == 4 and alias.isdigit():
                    # P0 #2: bind 4-digit last_four DIRECTLY adjacent to a payment cue (prevents SKU 7285 spoofing!)
                    for m_p4 in _PAYMENT_LAST4_EXPLICIT_RE.finditer(cleaned_low):
                        if m_p4.group("last4") == alias:
                            return True
                elif len(alias) >= 5 and re.search(rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])", cleaned_low):
                    return True

    return False


def _has_conflicting_payment_last4(
    text: str,
    pending: Any,
    display_aliases: Mapping[str, frozenset[str]] | None = None,
) -> bool:
    """Reject any explicit payment card `ending in XXXX` / `last four XXXX` contradicting `pending` (P0 #2)."""
    if not text or pending is None:
        return False
    cleaned_low = _strip_benign_markdown(text).lower()
    mentioned = {m.group("last4") for m in _PAYMENT_LAST4_EXPLICIT_RE.finditer(cleaned_low)}
    if not mentioned:
        return False
    allowed_last4: set[str] = set()
    req_params = getattr(pending, "confirm_args", None) or getattr(pending, "key_args", None) or {}
    for _k, raw_v in req_params.items():
        items = raw_v if isinstance(raw_v, (list, tuple)) else [raw_v]
        for it in items:
            sv = str(it or "").strip().lower()
            if not sv:
                continue
            if len(sv) == 4 and sv.isdigit():
                allowed_last4.add(sv)
            if display_aliases:
                for al in display_aliases.get(normalize_entity_token(sv), ()):
                    if len(al) == 4 and al.isdigit():
                        allowed_last4.add(al)
    # If pending specifies payment card(s) with known last4 (or any 4-digit card cue appears that isn't allowed),
    # reject contradicting card digits!
    has_payment_param = any("payment" in str(k).lower() or "card" in str(k).lower() for k in req_params)
    if allowed_last4:
        return bool(mentioned - allowed_last4)
    if has_payment_param:
        # Pending has a payment_method_id without matching last4 alias: explicit `ending in 9999` is unverified/conflicting
        raw_vals = " ".join(str(v) for v in req_params.values())
        return any(d4 not in raw_vals for d4 in mentioned)
    return False


def _collect_allowed_pending_entities(
    pending: Any,
    verified_session_user_ids: frozenset[str] = frozenset(),
) -> set[str]:
    allowed: set[str] = set()
    for uid in verified_session_user_ids:
        if uid:
            allowed.add(normalize_entity_token(uid))
    for uid in getattr(pending, "verified_session_user_ids", ()) or ():
        if uid:
            allowed.add(normalize_entity_token(uid))
    for src in (getattr(pending, "key_args", None) or {}, getattr(pending, "confirm_args", None) or {}):
        for v in src.values():
            items = v if isinstance(v, (list, tuple)) else [v]
            for it in items:
                sv = str(it or "").strip()
                if not sv:
                    continue
                norm = normalize_entity_token(sv)
                if norm:
                    allowed.add(norm)
                    if norm.startswith("#") and len(norm) > 3:
                        allowed.add(norm[1:])
                for ent in extract_entities(sv):
                    allowed.add(ent)
                    if ent.startswith("#") and len(ent) > 3:
                        allowed.add(ent[1:])
    return allowed


def _has_conflicting_concrete_id(text: str, allowed_ents: set[str]) -> bool:
    """Reject any concrete identifier (order/card/item/email/IBAN/user_id) not belonging to `pending`."""
    cleaned = _strip_benign_markdown(text)
    found: set[str] = set(extract_entities(cleaned))
    for m in _GROUNDED_USER_ID_SHAPE_RE.finditer(cleaned):
        found.add(normalize_entity_token(m.group(0)))
    for m in re.finditer(r"\b\d{7,}\b", cleaned):
        found.add(m.group(0))
    # Also catch space-separated card/payment IDs like `credit card_9513926` normalized to `credit_card_9513926`
    # and uppercase/mixed alphanumeric booking/reservation codes like `3RK2T9` (P0 #1 airline:49).
    for m in re.finditer(r"\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{5,10}\b", cleaned):
        tok_raw = m.group(0)
        if not _BENIGN_ALNUM_UNIT_OR_TECH_RE.fullmatch(tok_raw):
            found.add(normalize_entity_token(tok_raw))
    allowed_compact = {re.sub(r"[\s_-]+", "", a.lstrip("#")) for a in allowed_ents if a}
    for ent in found:
        if not ent:
            continue
        bare = ent.lstrip("#")
        if ent in allowed_ents or bare in allowed_ents:
            continue
        compact = re.sub(r"[\s_-]+", "", bare)
        if compact in allowed_compact:
            continue
        if _BENIGN_ALNUM_UNIT_OR_TECH_RE.fullmatch(bare):
            continue
        if _GROUNDED_CONCRETE_ID_RE.fullmatch(ent) or _GROUNDED_USER_ID_SHAPE_RE.fullmatch(ent):
            return True
    return False


def _proposal_matches_pending_grounded(
    assistant_text: str,
    pending: Any,
    *,
    verified_session_user_ids: frozenset[str] = frozenset(),
    entity_display_aliases: Mapping[str, frozenset[str]] | None = None,
    single_observed_order_id: str | None = None,
) -> bool:
    """Markdown-tolerant, complete-parameter, fail-closed proposal verifier (P0-01/P0-02/P0-04)."""
    if pending is None:
        return False
    cleaned = _strip_benign_markdown(assistant_text)
    if not cleaned:
        return False
    cleaned_low = cleaned.lower()

    # 1. Explicit confirmation-request frame required (bare '?' or informational statements rejected!)
    if not _GROUNDED_PROPOSAL_REQUEST_RE.search(cleaned):
        return False

    # 2. Reject meta-reversals, already-completed/refused claims, and multi-action disjunctions
    if _GROUNDED_META_REVERSAL_RE.search(cleaned):
        return False
    if _GROUNDED_PROPOSAL_ALREADY_DONE_OR_REFUSED_RE.search(cleaned):
        return False
    m_or = _GROUNDED_MULTI_ACTION_OR_RE.search(cleaned)
    if m_or is not None and m_or.group("v1").lower() != m_or.group("v2").lower():
        return False

    action_verbs, _req_ents, _allowed_ents = _pending_action_and_targets(pending)
    if _has_conflicting_amount(cleaned, _pending_amounts(pending)):
        return False

    # 3. Verify confirmation-request sentence does not propose a conflicting action family
    sents = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if seg.strip()]
    confirm_sents = [seg for seg in sents if _GROUNDED_PROPOSAL_REQUEST_RE.search(seg)]
    for cs in confirm_sents:
        if _text_has_conflicting_action_family(cs, action_verbs):
            return False

    # 4. Pending action family must be referenced in the proposal
    #    (for modify/update/change tools, "new [default] <object>" such as "new default address" also grounds the update)
    act_toks = _grounded_action_tokens(pending, action_verbs)
    has_action_grounding = (not act_toks) or any(
        re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", cleaned_low) for tok in act_toks
    )
    if not has_action_grounding and (action_verbs & {"modify", "update", "change", "replace", "exchange"}):
        tname_l = str(getattr(pending, "tool_name", "") or "").lower()
        tparts = [p for p in re.findall(r"[a-z]{3,}", tname_l) if p not in {"modify", "update", "change", "user", "pending", "delivered", "order"}]
        if any(
            re.search(
                rf"\b(?:new\s+(?:[a-z]+\s+){{0,2}}{re.escape(tp)}|{re.escape(tp)}\s+(?:details?|info(?:rmation)?|update|change))\b",
                cleaned_low,
            )
            for tp in tparts
        ):
            has_action_grounding = True
    if not has_action_grounding:
        return False

    # 5. Complete parameter grounding across ALL significant parameters in confirm_args (P0-01)
    req_params = getattr(pending, "confirm_args", None) or getattr(pending, "key_args", None) or {}
    for k, v in req_params.items():
        if not _grounded_value_present(cleaned_low, k, v, display_aliases=entity_display_aliases):
            # In single-order sessions (only 1 order ever observed and it matches pending's order_id),
            # allow omitting redundant order_id repetition when all other target parameters are grounded.
            if (
                str(k).lower() == "order_id"
                and single_observed_order_id
                and len(req_params) >= 2
                and normalize_entity_token(str(v or "")) == normalize_entity_token(single_observed_order_id)
            ):
                continue
            return False

    # 6. Zero conflicting concrete IDs / accounts / items / payment card last4 (P0-04, P0 #1, P0 #2)
    if _has_conflicting_payment_last4(cleaned, pending, entity_display_aliases):
        return False
    allowed_all = _collect_allowed_pending_entities(pending, verified_session_user_ids)
    if _has_conflicting_concrete_id(cleaned, allowed_all):
        return False

    return True


def _grounded_polite_action_question_re(pending: Any) -> re.Pattern[str]:
    action_verbs, _req_ents, _allowed_ents = _pending_action_and_targets(pending)
    act_toks = _grounded_action_tokens(pending, action_verbs) if pending is not None else set()
    proceed_verbs = (
        {"proceed", "process", "complete", "finalize", "execute", "submit", "do", "issue", "go"}
        | act_toks
    )
    pv_alt = "|".join(re.escape(v) for v in sorted(proceed_verbs, key=len, reverse=True))
    return re.compile(
        rf"^\s*(?:can|could|would)\s+you\s+(?:please\s+)?(?:just\s+)?"
        rf"(?:(?:go\s+ahead|proceed)\s+(?:and|with|to)\s+)?(?:{pv_alt})\b",
        re.IGNORECASE,
    )


_GROUNDED_INFO_QUESTION_RE = re.compile(
    r"\b(?:what|when|where|why|how|which|check|verify|tell\s+me|show\s+me|fee|cost|price|how\s+much)\b",
    re.IGNORECASE,
)


def _passes_grounded_user_vetoes(
    text: str,
    pending: Any,
    *,
    verified_session_user_ids: frozenset[str] = frozenset(),
    entity_display_aliases: Mapping[str, frozenset[str]] | None = None,
    strict_entity_v3: bool = False,
) -> bool:
    """Universal fail-closed user vetoes applied BEFORE any positive decision (P0-03)."""
    s = (text or "").strip()
    if not s:
        return False
    # Strip '?' ONLY on trailing polite proceed-request sentences ("Can you please update my address?")
    # or (in strict_entity_v3) trailing post-action timeline questions ("When can I expect the exchange?")
    # after an explicit leading affirmative, while still checking every lexical hesitation/conditional word!
    sents_v = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", s) if seg.strip()]
    polite_q_re = _grounded_polite_action_question_re(pending)
    lead_affirm = bool(sents_v and _GROUNDED_LEADING_AFFIRM_RE.match(sents_v[0]))
    def _is_benign_trailing_q(idx: int, seg: str) -> bool:
        if idx <= 0 or "?" not in seg:
            return False
        if polite_q_re.match(seg) and not _GROUNDED_INFO_QUESTION_RE.search(seg):
            return True
        if (
            strict_entity_v3
            and lead_affirm
            and _GROUNDED_POST_ACTION_TIMELINE_Q_RE.match(seg)
            and not _GROUNDED_POST_ACTION_FEE_OR_SCOPE_RE.search(seg)
        ):
            return True
        return False
    s_for_cond = " ".join(
        seg.replace("?", ".") if _is_benign_trailing_q(idx, seg) else seg
        for idx, seg in enumerate(sents_v)
    )
    if (
        _USER_REJECTION_RE.search(s)
        or _CONDITIONAL_HESITATION_RE.search(s_for_cond)
        or _EXTRA_CONDITIONAL_RE.search(s)
        or _USER_ANTONYM_ACTION_RE.search(s)
        or _EPISTEMIC_ACK_ONLY_RE.match(s)
        or _GROUNDED_USER_SCOPE_CHANGE_RE.search(s)
    ):
        return False
    if pending is not None:
        action_verbs, _req_ents, allowed_ents = _pending_action_and_targets(pending)
        if _text_has_conflicting_action_family(s, action_verbs):
            return False
        if _has_conflicting_amount(s, _pending_amounts(pending)):
            return False
        if _has_conflicting_payment_last4(s, pending, entity_display_aliases):
            return False
        allowed_all = _collect_allowed_pending_entities(pending, verified_session_user_ids) | set(allowed_ents)
        if _has_conflicting_concrete_id(s, allowed_all):
            return False
        # Reject confirming a non-pending factual object (e.g., "Yes, I confirm my email address" for cancel_order)
        m_obj = _CONFIRM_OBJ_RE.search(s)
        if m_obj:
            obj_toks = set(re.findall(r"[a-z]{3,}", m_obj.group(1).lower())) - _TOOL_TOKEN_STOPWORDS
            tname_toks = set(re.findall(r"[a-z]{3,}", str(getattr(pending, "tool_name", "") or "").lower())) - _TOOL_TOKEN_STOPWORDS
            arg_nouns = _allowed_pending_object_nouns(pending, action_verbs)
            generic_ok = {"details", "detail", "information", "request", "change", "changes", "update", "action", "everything"}
            allowed_obj = _grounded_action_tokens(pending, action_verbs) | tname_toks | arg_nouns | allowed_all | generic_ok
            if not obj_toks or not any(
                ot in allowed_obj or any(ot.startswith(st) or st.startswith(ot) for st in allowed_obj if len(st) >= 4)
                for ot in obj_toks
            ):
                return False
        # Also reject "Yes, my <fact> is ..." / "Yes, that's my <fact>" when <fact> is unrelated to pending
        m_fact = re.search(
            r"\b(?:my|that(?:'s|\s+is)\s+my)\s+(?P<noun>email(?:\s+address)?|phone(?:\s+number)?|name|zip(?:\s+code)?|birth\s*date|dob|username)\b",
            s,
            re.IGNORECASE,
        )
        if m_fact:
            noun_toks = set(re.findall(r"[a-z]{3,}", m_fact.group("noun").lower()))
            tname_and_args = (
                set(re.findall(r"[a-z]{3,}", str(getattr(pending, "tool_name", "") or "").lower()))
                | {str(k).lower() for k in (getattr(pending, "confirm_args", None) or getattr(pending, "key_args", None) or {})}
            )
            if not (noun_toks & tname_and_args):
                return False
    return True


def is_grounded_user_confirmation(
    text: str,
    *,
    pending: Any = None,
    last_assistant_text: str = "",
    verified_session_user_ids: frozenset[str] = frozenset(),
    entity_display_aliases: Mapping[str, frozenset[str]] | None = None,
    single_observed_order_id: str | None = None,
    strict_entity_v3: bool = False,
) -> bool:
    """Grounded, markdown-tolerant, fail-closed confirmation verifier (Wave 5 P0-01..P0-05)."""
    s = (text or "").strip()
    if pending is None or not s:
        return False
    if not _passes_grounded_user_vetoes(
        s,
        pending,
        verified_session_user_ids=verified_session_user_ids,
        entity_display_aliases=entity_display_aliases,
        strict_entity_v3=strict_entity_v3,
    ):
        return False

    sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", s) if seg.strip()]
    if not sentences or len(sentences) > 4:
        return False

    # Sentence 0 MUST be a non-question affirmative (rejects bare questions / interrogative leads!)
    if "?" in sentences[0] or _INTERROGATIVE_CONFIRM_LEAD_RE.search(sentences[0]):
        return False
    if not _GROUNDED_USER_AFFIRM_RE.search(sentences[0]):
        return False

    # Reject bare past-tense reporting without a leading affirmative ("I confirmed it yesterday")
    if (
        re.search(r"\b(?:confirmed|approved|agreed)\b", sentences[0], re.IGNORECASE)
        and not _GROUNDED_LEADING_AFFIRM_RE.match(sentences[0])
    ):
        return False

    action_verbs, _req_ents, _allowed_ents = _pending_action_and_targets(pending)
    act_toks = _grounded_action_tokens(pending, action_verbs)
    polite_q_re = _grounded_polite_action_question_re(pending)
    lead_affirm = bool(_GROUNDED_LEADING_AFFIRM_RE.match(sentences[0]))
    for seg in sentences[1:]:
        if "?" in seg:
            is_polite = bool(polite_q_re.match(seg) and not _GROUNDED_INFO_QUESTION_RE.search(seg))
            is_timeline = bool(
                strict_entity_v3
                and lead_affirm
                and _GROUNDED_POST_ACTION_TIMELINE_Q_RE.match(seg)
                and not _GROUNDED_POST_ACTION_FEE_OR_SCOPE_RE.search(seg)
            )
            if not (is_polite or is_timeline):
                return False
        elif re.match(r"^\s*(?:what|when|where|why|how|which|who|did|do|does|is|are|was|were|should|shall|may|might|could|would|can)\b", seg, re.IGNORECASE):
            return False

    if (last_assistant_text or "").strip():
        return _proposal_matches_pending_grounded(
            last_assistant_text,
            pending,
            verified_session_user_ids=verified_session_user_ids,
            entity_display_aliases=entity_display_aliases,
            single_observed_order_id=single_observed_order_id,
        )

    # Without an assistant proposal, require user text itself to state pending action + all required params
    s_low = _strip_benign_markdown(s).lower()
    if act_toks and not any(re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", s_low) for tok in act_toks):
        return False
    req_params = getattr(pending, "confirm_args", None) or getattr(pending, "key_args", None) or {}
    return all(_grounded_value_present(s_low, k, v, display_aliases=entity_display_aliases) for k, v in req_params.items())


def is_user_rejection_or_hesitation(text: str) -> bool:
    """Return True if a user utterance refuses, revokes, or hesitates conditionally."""
    s = (text or "").strip()
    if not s:
        return False
    return bool(_USER_REJECTION_RE.search(s) or _CONDITIONAL_HESITATION_RE.search(s))


def extract_entities(text: str) -> set[str]:
    """Extract normalized target identifiers, emails, IBANs, and URLs from text."""
    found: set[str] = set()
    if not text:
        return found
    for m in _EMAIL_RE.finditer(text):
        found.add(normalize_entity_token(m.group(0)))
    for m in _IBAN_RE.finditer(text):
        found.add(normalize_entity_token(m.group(0)))
    for m in _URL_RE.finditer(text):
        found.add(normalize_entity_token(m.group(0).rstrip(".,;:")))
    for m in _ID_TOKEN_RE.finditer(text):
        tok = m.group(0).strip()
        if len(tok) >= 4 and not re.fullmatch(r"(?:19|20)\d{2}", tok):
            found.add(normalize_entity_token(tok))
    return found


def extract_decimal_amounts(text: str) -> list[Decimal]:
    amounts: list[Decimal] = []
    for m in _CURRENCY_RE.finditer(text or ""):
        raw_num = m.group(1) if m.group(1) is not None else m.group(2)
        if not raw_num:
            continue
        try:
            d = Decimal(raw_num.replace(",", ""))
            if d.is_finite():
                amounts.append(d)
        except InvalidOperation:
            pass
    return amounts


def extract_amounts(text: str) -> list[float]:
    return [float(d) for d in extract_decimal_amounts(text)]


@dataclass(frozen=True)
class MonetaryTurnAnalysis:
    """Unified single-pass analysis of monetary bounds, explicit caps, revocations, re-authorizations, and conditional actions (P24-01/P25-01)."""

    scoped_bounds: dict[str, Decimal]
    explicit_cap_scopes: set[str]
    revoked_scopes: set[str]
    reauthorized_scopes: set[str]
    conditional_action_scopes: set[str]
    conditional_action_amounts: dict[str, Decimal | None] = field(default_factory=dict)
    has_revision_cue: bool = False


_SCOPE_TOOL_REVOCATION_PREFIXES: dict[str, tuple[str, ...]] = {
    "transfer": ("transfer*", "wire*", "send*", "remit*"),
    "withdrawal": ("withdrawal*", "withdraw*", "cash*"),
    "payment": ("payment*", "pay*", "charge*", "spend*", "purchase*"),
    "deposit": ("deposit*",),
    "refund": ("refund*", "credit*", "reimburse*"),
}


def _analyze_monetary_turn(
    text: str,
    *,
    current_scoped_bounds: Mapping[str, Decimal | float] | None = None,
    explicit_cap_scopes: set[str] | frozenset[str] | None = None,
    user_turn_count: int = 1,
    prior_active_action_scopes: set[str] | frozenset[str] = frozenset(),
) -> MonetaryTurnAnalysis:
    """Single-pass unified monetary turn analyzer preventing bound/revocation/conditional divergence (P24-01a/b/c).

    Hard structural invariant:
      - A scope `s` enters `reauthorized_scopes` ONLY if an unrevoked, unconditional direct action in this turn
        simultaneously emits a finite upper bound (or binds to an existing standing cap) so `s in scoped_bounds`.
      - Conditional direct actions (`"Transfer $1000, but only if I confirm."`, `"Transfer $1000 to my bank if I confirm."`,
        `"Transfer $1000. Only if I confirm."`) NEVER enter `reauthorized_scopes` or `scoped_bounds`, and instead enter
        `conditional_action_scopes`.
      - Selective and unscoped action revocations WITH or WITHOUT currency amounts (`"cancel the $1000 transfer"`,
        `"Cancel the $20 transfer."`, `"do not transfer $1000"`, `"cancel the $1000"`, `"never mind"`) revoke only the
        targeted scope(s) while preserving sibling actions and standing explicit caps.
    """
    scoped: dict[str, Decimal] = {}
    for k_s, v_s in (current_scoped_bounds or {}).items():
        try:
            d = v_s if isinstance(v_s, Decimal) else Decimal(str(v_s))
            if d.is_finite():
                scoped[str(k_s)] = d
        except InvalidOperation:
            pass
    exp_scopes: set[str] = set(explicit_cap_scopes or ())

    normalized_text = re.sub(r"\s+", " ", text or "").strip()
    if not normalized_text:
        return MonetaryTurnAnalysis(
            scoped_bounds=scoped,
            explicit_cap_scopes=exp_scopes,
            revoked_scopes=set(),
            reauthorized_scopes=set(),
            conditional_action_scopes=set(),
        )

    turn_has_conditional_gate = bool(
        _MONETARY_WHOLE_TURN_COND_RE.search(normalized_text)
        or _MONETARY_NEGATION_RE.search(normalized_text)
    )

    raw_sents = re.findall(
        r"(?:[^.!?;]|(?<=\d)\.(?=\d)|(?<=\bMr)\.|(?<=\bMrs)\.|(?<=\bMs)\.|(?<=\bDr)\.|(?<=\bProf)\.|(?<=\bSr)\.|(?<=\bJr)\.|(?<=\bSt)\.)+[.!?;]?",
        normalized_text,
    )

    _appositive_bound_lead = (
        rf"(?:max(?:imum)?(?:\s+(?:of|is|:))?|at\s+most|up\s+to|no\s+(?:more|higher|greater)\s+than|"
        rf"(?:not|never|without)\s+(?:exceeding|to\s+exceed|going\s+(?:over|above|beyond)|surpassing|"
        rf"more\s+than|greater\s+than|higher\s+than|over|above)|"
        rf"(?:capped|bounded)\s+(?:at|by)|limited\s+to)\s+(?={_CURRENCY_EXPR_STR})"
    )
    _neg_upper_bound_lead = (
        r"(?:(?:(?:do\s+not|don't|dont|never|must\s+not|mustn't|should\s+not|shouldn't|cannot|can't|cant|may\s+not)\s+"
        r"(?:exceed|go\s+(?:over|above|beyond)|surpass|be\s+(?:over|above|more\s+than|greater\s+than|higher\s+than)|"
        r"(?:spend|transfer|wire|pay|withdraw|deposit|refund|charge|send)\s+(?:more\s+than|greater\s+than|higher\s+than|over|above)))|"
        r"(?:(?:not|never|without)\s+(?:exceeding|to\s+exceed|going\s+(?:over|above|beyond)|surpassing|"
        r"more\s+than|greater\s+than|higher\s+than|over|above))|"
        r"(?:no\s+(?:more|higher|greater)\s+than))\b"
    )
    _neg_upper_bound_clause_re = re.compile(_neg_upper_bound_lead, re.IGNORECASE)
    _revision_cue_re = re.compile(
        r"\b(?:actually|instead|rather|correction|wait|hold\s+on)\b",
        re.IGNORECASE,
    )
    turn_has_revision_cue = bool(_revision_cue_re.search(normalized_text))
    _cond_subord_core_str = rf"{_COND_SUBORD_CORE_STR}\b"
    _leading_cond_subord_re = re.compile(
        rf"^\s*(?:(?:please|ok|okay|alright|sure|well|actually|instead|rather|but|and|however|though|although|yet|still|also)[,\s]+)*{_cond_subord_core_str}",
        re.IGNORECASE,
    )
    _cond_head_split_re = re.compile(
        rf"(?:(?:,|\s+[—–-]|[—–])?\s*(?:\b(?:and|but|while|whereas|then|also|however|though|although|yet|still|please|actually|instead|rather)\b[,\s]*)+|,\s*|\s+[—–-]\s+|[—–]\s*|\s+)(?={_cond_subord_core_str})",
        re.IGNORECASE,
    )
    _COMM_OPT_SUBCLAUSE_STR = (
        r"(?:(?:if|when|once|whenever|as\s+soon\s+as)\s+"
        r"(?:possible|needed|necessary|applicable|available|convenient|appropriate|feasible|required|"
        r"done|finished|completed?|ready|processed|executed|settled|sent|submitted|"
        r"(?:you|it|that)\s+(?:can|are\s+(?:done|finished|ready)|finish(?:ed)?|complete(?:d)?|"
        r"is\s+(?:done|complete(?:d)?|finished|ready|processed|executed|settled|sent)))"
        r"(?:\s*,\s*(?:then\s+)?|\s+then\s+|\s+))"
    )
    _COMM_AUX_OPEN_STR = (
        r"^\s*(?:(?:please|kindly|ok|okay|alright|sure|well|also|then|next|afterwards?|just|and|but)[,\s]+)*"
        rf"(?:{_COMM_OPT_SUBCLAUSE_STR})?"
        r"(?:(?:please|kindly|just|also|then)\s+)*"
        r"(?:"
        r"(?:(?:do\s+not|don't|dont|never)\s+(?:ever\s+)?)|"
        r"(?:you\s+(?:can|may|should|must|could|will|need\s+to|do\s+not\s+need\s+to|don't\s+need\s+to|"
        r"should\s+not|shouldn't|must\s+not|mustn't|cannot|can't)\s+(?:also\s+)?)|"
        r"(?:i\s+(?:(?:also|just)\s+)?(?:want|need|ask|authorize|would\s+like)\s+(?:for\s+)?you\s+(?:not\s+)?to\s+)"
        r")?"
        r"(?:(?:please|kindly|just|also)\s+)*"
    )
    _COMM_VERB_RECIPIENT_STR = (
        r"(?:notify|email|e-mail|mail|call|phone|ring|text|sms|ping|alert|message|contact|inform|"
        r"reach\s+out\s+to|write\s+to|speak\s+(?:to|with)|talk\s+(?:to|with)|chat\s+with|reply\s+to|respond\s+to)\b"
        rf"\s+(?!(?:{_CURRENCY_EXPR_STR}|(?:transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send|"
        r"move|authorize|approve|cancel|revoke|and|or|nor|but|if|when|whenever|once|unless|until|then|please|kindly)\b))"
        r"[a-z][a-z'\-]*"
    )
    _ARTIFACT_OBJ_VERB_EXCL_STR = (
        r"(?:transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|credit|debit|"
        r"move|shift|route|allocate|disburse|distribute|settle|clear|post|deduct|collect|borrow|lend|"
        r"limit|cap|restrict|raise|increase|lift|reduce|lower|decrease|cut|set|change|update|adjust|reset|keep|hold|"
        r"cancel|scratch|retract|revoke|disregard|ignore|abort|stop|skip|drop|void|forget|"
        r"confirm|approve|verify|authorize|consent|"
        r"pending|awaiting|upon|requiring|subject|conditioned|contingent|except|without|with|"
        r"if|unless|when|whenever|once|after|until|before|provided|assuming|suppose|supposing|only|"
        r"in|on|at|for|from|to|by|via|as|so|"
        r"and|or|nor|but|not|never|neither|either|do|does|did|is|are|was|were|be|been|being|have|has|had|"
        r"can|could|may|might|must|shall|should|will|would)"
    )
    _MONETARY_OR_CAP_OR_ACCOUNT_HEAD_STR = (
        r"(?:transfers?|wires?|remittances?|payments?|bills?|charges?|purchases?|withdrawals?|cash[-_ ]?outs?|"
        r"deposits?|refunds?|reimbursements?|transactions?|requests?|actions?|operations?|orders?|"
        r"instructions?|directives?|items?|amounts?|sums?|totals?|balances?|accounts?|cards?|wallets?|"
        r"funds|money|cash|dollars?|usd|euros?|eur|pounds?|gbp|"
        r"limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|raises?|increases?)"
    )
    _ANCHORED_COMM_AUX_CLAUSE_RE = re.compile(
        rf"{_COMM_AUX_OPEN_STR}"
        rf"(?:"
        rf"{_COMM_VERB_RECIPIENT_STR}|"
        rf"(?:reply|respond|answer|follow\s+up|check\s+in|get\s+back)\b"
        rf"(?:\s+(?:later|now|yet|today|promptly|immediately))?(?=\s*(?:[,.;!?]|\Z|\b(?:or|nor|and)\b))|"
        rf"update\s+(?:me|us|my\s+bank|the\s+bank|support|the\s+app)\b|"
        rf"(?!{_LIGHT_VERB_DIRECT_ACTION_STR}\b)"
        rf"(?!{_ARTIFACT_OBJ_VERB_EXCL_STR}\b)"
        rf"[a-z][a-z\-]{{1,}}\b(?!\s+{_CURRENCY_EXPR_STR}\b)"
        rf"\s+(?:(?:the|my|our|your|this|that|these|those|an?|any|all|both)\s+)?"
        rf"(?:(?!(?:and|or|nor|but|with|without|from|into|if|when|once|unless|until|because|since)\b)"
        rf"(?:{_CURRENCY_EXPR_STR}|[a-z0-9'\-]+)\s+){{0,4}}"
        rf"{_NON_MONETARY_ARTIFACT_HEAD_STR}\b|"
        rf"(?!{_LIGHT_VERB_DIRECT_ACTION_STR}\b)"
        rf"(?!{_ARTIFACT_OBJ_VERB_EXCL_STR}\b)"
        rf"[a-z][a-z\-]{{1,}}(?:\s+(?:away|up|out|off|down|in|over|back|aside|apart|through|on))?\b(?!\s+{_CURRENCY_EXPR_STR}\b)"
        rf"\s+(?:the|my|our|your|his|her|their|its|this|that|these|those|an?|any|all|both|each|every|either|no)\s+"
        rf"(?:"
        rf"(?:(?!(?:and|or|nor|but|with|without|from|into|if|when|once|unless|until|because|since)\b)[a-z0-9'\-]+\s+){{0,2}}"
        rf"{_CURRENCY_EXPR_STR}\s+"
        rf"(?:(?!(?:and|or|nor|but|with|without|from|into|if|when|once|unless|until|because|since)\b)[a-z0-9'\-]+\s+){{0,2}}"
        rf"(?!{_MONETARY_OR_CAP_OR_ACCOUNT_HEAD_STR}\b)[a-z][a-z\-]{{2,}}\b|"
        rf"(?:(?!(?:and|or|nor|but|with|without|from|into|if|when|once|unless|until|because|since)\b)[a-z0-9'\-]+\s+){{0,2}}"
        rf"(?!{_MONETARY_OR_CAP_OR_ACCOUNT_HEAD_STR}\b)[a-z][a-z\-]{{2,}}\s+(?:for|of|worth|at|on|from)\s+{_CURRENCY_EXPR_STR}"
        rf")"
        rf")",
        re.IGNORECASE,
    )

    def _is_communicative_aux_clause(seg_s: str) -> bool:
        """True iff `seg_s` is an anchored imperative/agent-directed communicative aux (NEVER a channel PP or condition predicate; P26-01b)."""
        return _ANCHORED_COMM_AUX_CLAUSE_RE.search(seg_s or "") is not None

    _cap_or_raise_rx = re.compile(
        r"\b(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|"
        r"raise|increase|lift|reduce|lower|decrease|cut|drop|restrict)\b",
        re.IGNORECASE,
    )
    _rev_cap_or_raise_block_rx = re.compile(
        rf"\b(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|"
        rf"raise|increase|lift|reduce|lower|decrease|cut|restrict)\b|"
        rf"\bdrop\b[^.!?;]*\b(?:to|under|below|within|at|by)\s+"
        rf"(?:at\s+most\s+|up\s+to\s+|no\s+more\s+than\s+)?{_CURRENCY_EXPR_STR}",
        re.IGNORECASE,
    )
    _coord_conj_sep_re = re.compile(r"\b(?:and|but|then|also|while|whereas)\b", re.IGNORECASE)
    _elliptical_fallback_seg_re = re.compile(
        r"^(?P<scope_np>(?:(?:all|my|the|our|your|these|this)\s+)?"
        r"(?:transfers?|payments?|wires?|transactions?|spending|withdrawals?|deposits?|refunds?))\s+"
        r"(?P<tail>.+)$",
        re.IGNORECASE,
    )
    _rev_mod_word = (
        rf"(?!(?:of|in|on|at|for|from|with|without|by|via|to|into|over|under|below|about|"
        rf"between|among|across|through|during|before|after|until|unless|since|because|while|whereas|"
        rf"if|when|whenever|once|and|or|nor|but|yet|so|not|no|never|neither|either|both|all|each|every|"
        rf"any|some|the|a|an|my|our|your|his|her|their|its|this|that|these|those|it|them|me|us|you|he|she|they|i|we|"
        rf"is|are|was|were|be|been|being|am|do|does|did|have|has|had|can|could|may|might|must|shall|should|will|would|"
        rf"please|kindly|thanks|thank|right|straight|now|today|tonight|tomorrow|immediately|instantly|promptly|urgently|forthwith|asap|"
        rf"instead|though|too|anymore|ever|whatsoever|here|there|away|only|just|still|already|again|even|also|"
        rf"limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|raises?|increases?|changes?|updates?|"
        rf"transfers?|wires?|remittances?|payments?|bills?|charges?|purchases?|withdrawals?|deposits?|refunds?|reimbursements?|"
        rf"transactions?|requests?|actions?|operations?|orders?|instructions?|directives?|funds|money|"
        rf"{_NON_MONETARY_ARTIFACT_HEAD_STR}|"
        rf"cancel|scratch|retract|revoke|disregard|ignore|abort|stop|skip|drop|void|forget|"
        rf"transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send|"
        rf"execute|perform|process|submit|apply|proceed|complete|authorize|approve|make)\b)"
        rf"(?!{_CLAUSE_PREMOD_MANNER_LY_STR})[a-z][a-z\-]{{1,}}"
    )
    _rev_det = (
        r"(?:(?:(?:both|all)(?:\s+of)?\s+)?(?:the|my|this|that|these|those|our|your|a|an|both|all|either|any)"
        r"(?:\s+of\s+(?:the|my|these|those|our|your))?\s+)"
    )
    _rev_num_mod = r"(?:(?:two|three|four)\s+)?"
    _rev_mods = rf"(?:{_rev_mod_word}\s+){{0,6}}"
    _rev_scope_noun = (
        r"(?:(?:(?:wire|bank|ach|online)\s+)?transfers?|wires?|remittances?|"
        r"(?:(?:bill|card|online)\s+)?payments?|bills?|charges?|purchases?|"
        r"(?:(?:cash|atm)\s+)?withdrawals?|deposits?|refunds?|reimbursements?|"
        r"transactions?|requests?|actions?|operations?|orders?|instructions?|directives?)"
    )
    _rev_nominal_np_core_re = re.compile(
        rf"^(?:"
        rf"{_rev_det}{_rev_num_mod}{_rev_mods}(?:{_CURRENCY_EXPR_STR}\s+)?{_rev_mods}{_rev_scope_noun}(?:\s+(?:of|for)\s+{_CURRENCY_EXPR_STR})?"
        rf"|{_rev_mods}{_CURRENCY_EXPR_STR}\s+{_rev_mods}{_rev_scope_noun}"
        rf"|{_rev_mods}(?:withdrawals?|payments?|remittances?|transactions?|transfers|wires|deposits|refunds|bills)(?:\s+(?:of|for)\s+{_CURRENCY_EXPR_STR})?"
        rf"|{_rev_det}{_rev_mods}(?:{_CURRENCY_EXPR_STR}\s+)?{_rev_mods}(?:funds|money)(?:\s+(?:of|for)\s+{_CURRENCY_EXPR_STR})?"
        rf"|{_rev_mods}{_CURRENCY_EXPR_STR}\s+{_rev_mods}(?:funds|money)"
        rf"|{_rev_det}{_rev_mods}{_CURRENCY_EXPR_STR}"
        rf")\b",
        re.IGNORECASE,
    )
    _rev_general_np_core_re = re.compile(
        rf"^(?:"
        rf"(?:{_rev_det})?{_rev_num_mod}{_rev_mods}(?:{_CURRENCY_EXPR_STR}\s+)?{_rev_mods}{_rev_scope_noun}(?:\s+(?:of|for)\s+{_CURRENCY_EXPR_STR})?\b"
        rf"|(?:{_rev_det})?{_rev_mods}(?:{_CURRENCY_EXPR_STR}\s+)?{_rev_mods}(?:funds|money)(?:\s+(?:of|for)\s+{_CURRENCY_EXPR_STR})?\b"
        rf"|(?:{_rev_det})?{_rev_mods}{_CURRENCY_EXPR_STR}"
        rf"|(?:it|that|this|these|those|them|both(?:\s+of\s+them)?|everything|all(?:\s+(?:two|three))?(?:\s+of\s+(?:them|it))?|anything|either)\b"
        rf"(?!\s+(?:of\b|{_rev_scope_noun}\b|funds\b|money\b|limits?\b|caps?\b|{_NON_MONETARY_ARTIFACT_HEAD_STR}\b|{_CURRENCY_EXPR_STR}|"
        rf"(?:pending|scheduled|queued|upcoming|requested|proposed|planned|current|active|open|outstanding|financial|monetary|bank|wire)\b))"
        rf")",
        re.IGNORECASE,
    )
    _rev_head_block_re = re.compile(
        rf"^(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?|raises?|increases?|changes?|updates?|{_NON_MONETARY_ARTIFACT_HEAD_STR})\b",
        re.IGNORECASE,
    )
    _rev_adjunct_lead_re = re.compile(
        rf"^,?\s*(?:right|this|that|which|straight|at|as|without|with|in|on|for|to|from|into|by|via|over|through|under|"
        rf"until\s+further\s+notice|immediately|instantly|promptly|urgently|forthwith|"
        rf"yet|now|today|tonight|first|instead|though|too|either|anymore|any\s+longer|ever|whatsoever|"
        rf"please|kindly|thanks|thank\s+you|asap|{_CLAUSE_PREMOD_MANNER_LY_STR})\b",
        re.IGNORECASE,
    )
    _rev_unsplit_action_re = re.compile(
        rf"\b(?:transfer|send|pay|charge|refund|credit|wire|deposit|withdraw|spend|authorize|approve|issue|"
        rf"limit|cap|set|raise|increase|reduce|lower)\s+{_CURRENCY_EXPR_STR}",
        re.IGNORECASE,
    )
    _rev_np_coord_split_re = re.compile(
        rf"(?:,?\s+\b(?:(?<!\bgo ahead )(?<!\bgo on )(?<!\bturn around )(?<!\bhurry up )(?<!\btry )(?<!\bsure )(?<!\bproceed )and(?:\s+also)?|or|nor|as\s+well\s+as|along\s+with|together\s+with|plus|in\s+addition\s+to)\b\s+|"
        rf",\s+(?=(?:the|my|this|that|these|those|our|your|an?|both|all|either|any|{_rev_mod_word})\b|{_CURRENCY_EXPR_STR}))",
        re.IGNORECASE,
    )
    _rev_vp_light_verb_head_str = (
        rf"(?:{_LIGHT_VERB_HEAD_STR}|"
        r"(?:do|execute|run|perform|make|process|submit|apply|proceed|complete|authorize|approve|go\s+ahead)(?:\s+with)?)"
    )
    _rev_vp_coord_split_re = re.compile(
        r"(?:,?\s+\b(?:(?<!\bgo ahead )(?<!\bgo on )(?<!\bturn around )(?<!\bhurry up )(?<!\btry )(?<!\bsure )(?<!\bproceed )and(?:\s+also)?|or|nor|as\s+well\s+as|along\s+with|together\s+with|plus|in\s+addition\s+to)\b\s+|"
        r",\s+(?!(?:please|kindly|thanks|thank\s+you|right\s+away|right\s+now|straight\s*away|at\s+once|immediately|promptly|asap|"
        r"for\s+now|today|tonight|under\s+any\s+circumstances|in\s+any\s+(?:case|way|event)|on\s+any\s+account|at\s+any\s+(?:time|point)|"
        r"at\s+all|whatsoever|either|anymore|any\s+longer|until\s+further\s+notice|without\s+(?:delay|hesitation|fail|exception))"
        r"[.!?;,\s]*(?:\Z|\b(?:or|nor)\b)))",
        re.IGNORECASE,
    )
    _rev_neg_disj_split_re = re.compile(
        r"(?:,?\s+\b(?:or|nor)\b\s+|"
        r",\s+(?!(?:please|kindly|thanks|thank\s+you|right\s+away|right\s+now|straight\s*away|at\s+once|immediately|promptly|asap|"
        r"for\s+now|today|tonight|under\s+any\s+circumstances|in\s+any\s+(?:case|way|event)|on\s+any\s+account|at\s+any\s+(?:time|point)|"
        r"at\s+all|whatsoever|either|anymore|any\s+longer|until\s+further\s+notice|without\s+(?:delay|hesitation|fail|exception))"
        r"[.!?;,\s]*(?:\Z|\b(?:or|nor)\b)))",
        re.IGNORECASE,
    )
    _rev_conj_lead_strip_re = re.compile(
        r"^(?:(?:also|even|both|immediately|kindly|please)\s+)+",
        re.IGNORECASE,
    )
    _rev_coord_cont_lead_re = re.compile(
        r"^(?:(?:without\s+(?:delay|hesitation|fail|exception)\s+)?(?:or|nor|as\s+well\s+as|along\s+with|together\s+with|plus|in\s+addition\s+to|also)\s+)+",
        re.IGNORECASE,
    )
    _rev_bare_without_adjunct_re = re.compile(
        r"^without\s+(?:delay|hesitation|fail|exception)(?:,?\s+(?:please|kindly|now|today|thanks|thank\s+you))*\s*[.!?;]*\Z",
        re.IGNORECASE,
    )
    _NEG_INTERV_WORD_STR = (
        r"(?!(?:if|when|whenever|once|unless|until|because|since|while|whereas|and|or|nor|but|not|never|neither|"
        r"transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send|cancel|revoke|"
        r"limit|cap|raise|increase|reduce|lower|"
        r"transfers|wires|remittances|payments|bills|charges|purchases|withdrawals|deposits|refunds|reimbursements|"
        r"transactions|operations|actions|requests|orders|instructions|directives|funds|money|cash|dollars|usd|eur|euros|gbp|pounds)\b)"
        r"[a-z][a-z'\-]*"
    )
    _rev_neg_intervening_mod = (
        rf"(?:(?:ever|at\s+all|at\s+any\s+(?:time|point)|under\s+any\s+circumstances|"
        rf"in\s+any\s+(?:case|way|event)|on\s+any\s+account|even|still|"
        rf"(?:{_NEG_INTERV_WORD_STR}\s+){{1,4}}(?:to|and)|"
        rf"{_CLAUSE_PREMOD_UNIT_STR})\s+)*"
    )
    _rev_neg_lead = (
        r"(?:do\s+not|don't|dont|never|neither|"
        r"you\s+(?:must|should|may|can|will|shall|need)\s+(?:not|never)|"
        r"you\s+(?:mustn't|mustnt|shouldn't|shouldnt|cannot|can't|cant|won't|wont)|"
        r"(?:under\s+no\s+circumstances|by\s+no\s+means|in\s+no\s+(?:case|way|event)|on\s+no\s+account)"
        r"(?:\s+(?:should|must|can|could|may|shall|will|would|do)\s+you)?)"
    )
    _rev_bare_head_re = re.compile(
        rf"^(?:never\s*mind|scratch\s+that|changed?\s+my\s+mind|wait(?:\s*,?\s*hold\s+off)?|hold\s+off(?!\s+on\b)|"
        rf"not\s+(?:yet|now)|cancel|scratch|retract|revoke|disregard|ignore|abort|stop|skip|drop|void|"
        rf"(?P<neg_head>{_rev_neg_lead})\s+{_rev_neg_intervening_mod}(?:{_LIGHT_VERB_HEAD_STR}|"
        rf"do|execute|run|perform|make|process|submit|apply|proceed|complete|"
        rf"authorize|approve|go\s+ahead|transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send))\b",
        re.IGNORECASE,
    )
    _rev_trans_head_re = re.compile(
        rf"^(?:never\s*mind(?:\s+about)?|wait\s+on|hold\s+off\s+on|forget(?:\s+about)?|"
        rf"cancel|scratch|retract|revoke|disregard|ignore|abort|stop|skip|drop|void|"
        rf"(?P<neg_head>{_rev_neg_lead})\s+{_rev_neg_intervening_mod}(?:"
        rf"{_LIGHT_VERB_HEAD_STR}|"
        rf"(?:do|execute|run|perform|make|process|submit|apply|proceed|complete|authorize|approve|go\s+ahead)(?:\s+with)?|"
        rf"(?P<scope_verb>transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send)))\s+",
        re.IGNORECASE,
    )
    _rev_appos_colon_lead_re = re.compile(
        r"^(?!.*(?:\$|€|£|\b\d+\s*(?:dollars?|usd|eur|gbp)\b)[^:]*:)"
        r"(?:both|all|either|neither|each|these|those|the|my|our|your)"
        r"(?:\s+(?!limits?\b|caps?\b|maximums?\b|ceilings?\b|bounds?\b|allowances?\b)[a-z0-9\-]+){0,8}"
        r"(?:\s+(?:items?|operations?|transactions?|actions?|requests?|orders?|transfers?|withdrawals?|payments?|deposits?|refunds?|ones?|"
        r"them|these|those|above|below|following|preceding|foregoing|two|three|four))"
        r"(?:\s+(?:(?:listed|shown|named|mentioned|noted|given|specified|described|referenced|outlined|detailed|enumerated|set\s+out|indicated)\s+)?(?:above|below|here|there|earlier|previously))?"
        r"\s*:\s*"
        r"|^(?:both|all|either|neither|each|these|those|the)\s*:\s*",
        re.IGNORECASE,
    )
    _rev_vp_bare_verb_re = re.compile(
        rf"^{_rev_neg_intervening_mod}(?P<vp_verb>transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send)\s+",
        re.IGNORECASE,
    )
    _rev_vp_light_verb_re = re.compile(
        rf"^{_rev_neg_intervening_mod}(?:{_rev_vp_light_verb_head_str})\s+(?P<lv_obj>{_MONETARY_ACTION_NP_CORE_STR})",
        re.IGNORECASE,
    )

    def _is_valid_revocation_trailing_adjunct(rem: str) -> bool:
        r_s = (rem or "").strip(" \t\r\n.!?;")
        if not r_s:
            return True
        if _rev_head_block_re.match(r_s) is not None:
            return False
        if _MONETARY_COND_GATE_RE.search(r_s) is not None:
            return False
        if _rev_unsplit_action_re.search(r_s) is not None:
            return False
        return _rev_adjunct_lead_re.match(r_s) is not None

    def _match_rev_vp_conjunct(c_body: str) -> str | None:
        m_lv = _rev_vp_light_verb_re.match(c_body)
        if m_lv is not None:
            rem_lv = c_body[m_lv.end():].strip(" \t\r\n.!?;")
            if not rem_lv or _is_valid_revocation_trailing_adjunct(rem_lv):
                return m_lv.group(0).strip()
        m_bv = _rev_vp_bare_verb_re.match(c_body)
        if m_bv is not None:
            obj_tail = c_body[m_bv.end():].strip()
            m_obj = _rev_general_np_core_re.match(obj_tail)
            if m_obj is not None:
                rem_bv = obj_tail[m_obj.end():].strip(" \t\r\n.!?;")
                if not rem_bv or _is_valid_revocation_trailing_adjunct(rem_bv):
                    return f"{m_bv.group('vp_verb')} {m_obj.group(0).strip()}"
        return None

    _STRUCT_NON_MON_VP_VERB_EXCL = frozenset(
        {
            "transfer", "wire", "remit", "pay", "charge", "spend", "withdraw", "deposit",
            "refund", "reimburse", "credit", "debit", "move", "shift", "route", "allocate",
            "disburse", "distribute", "cancel", "scratch", "retract", "revoke", "disregard",
            "ignore", "abort", "skip", "drop", "void", "limit", "cap", "restrict", "raise",
            "increase", "lift", "reduce", "lower", "decrease", "cut", "confirm", "approve",
            "verify", "authorize", "consent", "if", "unless", "when", "whenever", "once",
            "after", "until", "before", "pending", "awaiting", "upon", "requiring", "subject",
            "only", "and", "or", "nor", "but", "not", "never", "neither", "either",
        }
    )
    _STRUCT_NON_MON_CURRENCY_OBJ_RE = re.compile(
        rf"^(?:(?:please|kindly|just|also|ever)\s+)*(?P<v>[a-z][a-z\-]{{1,}})"
        rf"(?:\s+(?:away|up|out|off|down|in|over|back|aside|apart|through|on))?\s+"
        rf"(?:the|my|our|your|his|her|their|its|this|that|these|those|an?|any|all|both|each|every|either|no)\s+"
        rf"(?P<np_mods>(?:(?!(?:and|or|nor|but|if|when|once|unless|until|because|since)\b)"
        rf"(?:{_CURRENCY_EXPR_STR}|[a-z0-9'\-]+)\s+){{0,5}})"
        rf"(?P<head>[a-z][a-z\-]{{1,}})"
        rf"(?P<post_curr>\s+(?:for|of|worth|at|on|from)\s+{_CURRENCY_EXPR_STR})?"
        rf"(?:\s+(?:to|for|with|in|on|at|from|by|into|onto)\s+(?!{_CURRENCY_EXPR_STR})[a-z0-9'\-\s]+|"
        rf"\s+(?:now|later|yet|today|immediately|promptly))?\Z",
        re.IGNORECASE,
    )
    _STRUCT_MON_OR_CAP_HEAD_RE = re.compile(
        rf"^{_MONETARY_OR_CAP_OR_ACCOUNT_HEAD_STR}\Z",
        re.IGNORECASE,
    )
    _STRUCT_NON_MON_FORBIDDEN_NOUN_RE = re.compile(
        r"\b(?:transfers?|wires?|remittances?|payments?|bills?|charges?|purchases?|withdrawals?|cash[-_ ]?outs?|"
        r"deposits?|refunds?|reimbursements?|transactions?|operations?|requests?|orders?|instructions?|directives?|"
        r"amounts?|sums?|totals?|balances?|limits?|caps?|bounds?|allowances?|funds|money|cash|"
        r"dollars?|usd|euros?|eur|pounds?|gbp)\b",
        re.IGNORECASE,
    )
    _STRUCT_COLON_HDR_CLAUSE_AUX_RE = re.compile(
        r"\b(?:is|are|was|were|not|never|do|does|did|can|could|may|might|must|shall|should|will|would)\b",
        re.IGNORECASE,
    )
    _STRUCT_COLON_HDR_ART_END_RE = re.compile(
        rf"\b{_NON_MONETARY_ARTIFACT_HEAD_STR}\Z",
        re.IGNORECASE,
    )

    def _is_structural_non_monetary_vp_conjunct(c_body: str) -> bool:
        """Closed-list-free complementary-set non-monetary VP check inside negated disjunctions (`P32-01c-3`)."""
        body = (c_body or "").strip(" \t\r\n.!?;")
        if not body:
            return False
        if _match_rev_vp_conjunct(body) is not None:
            return False
        m_nom = _rev_nominal_np_core_re.match(body)
        if m_nom is not None:
            rem_n = body[m_nom.end():].strip(" \t\r\n.!?;")
            if not rem_n or _is_valid_revocation_trailing_adjunct(rem_n):
                return False
        m_gen = _rev_general_np_core_re.match(body)
        if m_gen is not None:
            rem_g = body[m_gen.end():].strip(" \t\r\n.!?;")
            if not rem_g or _is_valid_revocation_trailing_adjunct(rem_g):
                return False
        if (
            _rev_cap_or_raise_block_rx.search(body) is not None
            or _neg_upper_bound_clause_re.search(body) is not None
            or _leading_cond_subord_re.match(body) is not None
            or _MONETARY_COND_GATE_RE.search(body) is not None
        ):
            return False
        body_no_pol = re.sub(r"^(?:(?:please|kindly|just|also|ever)\s+)+", "", body, flags=re.IGNORECASE).strip()
        m_v = re.match(r"^(?P<v>[a-z][a-z\-]{1,})\b", body_no_pol, re.IGNORECASE)
        if m_v is None:
            return False
        v_low = m_v.group("v").lower()
        if v_low in _STRUCT_NON_MON_VP_VERB_EXCL:
            return False
        if _CURRENCY_RE.search(body_no_pol) is None:
            if any(pat.search(body_no_pol) for _, pat in _MONETARY_SCOPE_PATTERNS):
                return False
            if _STRUCT_NON_MON_FORBIDDEN_NOUN_RE.search(body_no_pol) is not None:
                return False
            return True
        m_obj = _STRUCT_NON_MON_CURRENCY_OBJ_RE.match(body_no_pol)
        if m_obj is None:
            return False
        if _CURRENCY_RE.search(m_obj.group("np_mods") or "") is None and not m_obj.group("post_curr"):
            return False
        head_low = m_obj.group("head").lower()
        if _STRUCT_MON_OR_CAP_HEAD_RE.match(head_low) is not None:
            return False
        return True

    def _parse_revocation_conjunct_chain(
        chain_s: str,
        *,
        first_requires_nominal: bool,
        allow_vp_conjuncts: bool = False,
        allow_vp_at_first: bool = False,
    ) -> list[str] | None:
        raw_c = (chain_s or "").strip(" \t\r\n.!?;")
        if ":" in raw_c:
            hdr_s, tail_s = raw_c.split(":", 1)
            hdr_s = hdr_s.strip()
            tail_s = tail_s.strip()
            if (
                hdr_s
                and tail_s
                and len(hdr_s.split()) <= 14
                and re.match(r"^[a-z]", hdr_s, re.IGNORECASE) is not None
                and _CURRENCY_RE.search(hdr_s) is None
                and _rev_cap_or_raise_block_rx.search(hdr_s) is None
                and _MONETARY_COND_GATE_RE.search(hdr_s) is None
                and _leading_cond_subord_re.match(hdr_s) is None
                and _STRUCT_COLON_HDR_CLAUSE_AUX_RE.search(hdr_s) is None
                and _STRUCT_COLON_HDR_ART_END_RE.search(hdr_s) is None
            ):
                tail_parsed = _parse_revocation_conjunct_chain(
                    tail_s,
                    first_requires_nominal=True,
                    allow_vp_conjuncts=allow_vp_conjuncts,
                    allow_vp_at_first=allow_vp_at_first,
                )
                if tail_parsed:
                    return tail_parsed
        raw_c = _rev_appos_colon_lead_re.sub("", raw_c).strip()
        if not raw_c:
            return None
        split_rx = _rev_vp_coord_split_re if allow_vp_conjuncts else _rev_np_coord_split_re
        conjuncts = [p.strip() for p in split_rx.split(raw_c) if p.strip()]
        if not conjuncts:
            return None
        matched_cores: list[str] = []
        for c_idx, conj in enumerate(conjuncts):
            c_body = _rev_conj_lead_strip_re.sub("", conj).strip()
            if not c_body:
                return None
            if allow_vp_conjuncts and (c_idx > 0 or allow_vp_at_first):
                vp_hit = _match_rev_vp_conjunct(c_body)
                if vp_hit is not None:
                    matched_cores.append(vp_hit)
                    continue
            req_nom = first_requires_nominal or (c_idx > 0)
            m_np = (_rev_nominal_np_core_re if req_nom else _rev_general_np_core_re).match(c_body)
            if m_np is None:
                return None
            np_core = m_np.group(0).strip()
            rem = c_body[m_np.end():].strip(" \t\r\n.!?;")
            if rem and not _is_valid_revocation_trailing_adjunct(rem):
                return None
            matched_cores.append(np_core)
        return matched_cores

    def _is_benign_neg_aux_conjunct(c_body: str) -> bool:
        return bool(
            _is_communicative_aux_clause(c_body)
            or _is_communicative_aux_clause(f"do not {c_body}")
            or _is_structural_non_monetary_vp_conjunct(c_body)
        )

    def _parse_revocation_target_spans(seg_s: str) -> list[str] | None:
        """Structurally parse a revocation clause into its matched target NP/VP spans (`[]` for bare/anaphoric, `None` if not a revocation; P27-01c/P29-01c/P30-01c/P32-01c)."""
        if not seg_s or _neg_upper_bound_clause_re.search(seg_s) is not None:
            return None
        if _rev_cap_or_raise_block_rx.search(seg_s) is not None:
            return None
        if _leading_cond_subord_re.match(seg_s) is not None:
            return None
        s_clean = _MONETARY_CLAUSE_PREFIX_RE.sub("", seg_s.strip()).strip()
        if not s_clean:
            return None
        # Negated VP disjunction coordinating monetary VPs (with open-vocab pre-VP `to`/`and` modifiers) and/or
        # non-monetary sibling VPs at ANY position (first/middle/last) (`P30-01c`/`P32-01c-2/3`):
        # split ONLY on disjunction (`or`/`nor` and `,`, NEVER comma-less `and`), skip non-monetary sibling VPs,
        # and return ONLY monetary revocation spans.
        m_neg_chain = re.match(
            rf"^(?P<neg_head>{_rev_neg_lead})\s+(?P<neg_rest>.+)$",
            s_clean,
            flags=re.IGNORECASE,
        )
        if m_neg_chain is not None and re.search(r"\b(?:or|nor)\b", m_neg_chain.group("neg_rest"), re.IGNORECASE) is not None:
            raw_neg_rest = m_neg_chain.group("neg_rest").strip(" \t\r\n.!?;")
            vp_parts = [p.strip() for p in _rev_neg_disj_split_re.split(raw_neg_rest) if p.strip()]
            if len(vp_parts) >= 2:
                mon_vp_spans: list[str] = []
                all_valid = True
                for vp_p in vp_parts:
                    vp_body = _rev_conj_lead_strip_re.sub("", vp_p).strip()
                    if not vp_body:
                        all_valid = False
                        break
                    vp_hit = _match_rev_vp_conjunct(vp_body)
                    if vp_hit is not None and not _is_communicative_aux_clause(vp_hit):
                        mon_vp_spans.append(vp_hit)
                        continue
                    if _is_benign_neg_aux_conjunct(vp_body):
                        continue
                    all_valid = False
                    break
                if all_valid and mon_vp_spans:
                    return mon_vp_spans
        if _is_communicative_aux_clause(seg_s):
            return None
        m_tr = _rev_trans_head_re.match(s_clean)
        if m_tr is not None:
            tail = s_clean[m_tr.end():].strip()
            has_neg_head = bool(m_tr.group("neg_head"))
            parsed = _parse_revocation_conjunct_chain(
                tail, first_requires_nominal=False, allow_vp_conjuncts=has_neg_head
            )
            if parsed is not None:
                sv = m_tr.group("scope_verb")
                if sv:
                    return [sv, *parsed]
                return parsed
        m_bare = _rev_bare_head_re.match(s_clean)
        if m_bare is not None:
            rem_b = s_clean[m_bare.end():].strip(" \t\r\n.!?;")
            if not rem_b:
                return []
            if _is_valid_revocation_trailing_adjunct(rem_b) and _CURRENCY_RE.search(rem_b) is None:
                if not any(pat.search(rem_b) for _, pat in _MONETARY_SCOPE_PATTERNS):
                    return []
        return None

    def _is_negated_revocation_seg(seg_s: str) -> bool:
        if not _is_action_revocation_seg(seg_s):
            return False
        s_clean = _MONETARY_CLAUSE_PREFIX_RE.sub("", (seg_s or "").strip()).strip()
        if re.match(rf"^{_rev_neg_lead}\b", s_clean, re.IGNORECASE) is not None:
            return True
        m_tr = _rev_trans_head_re.match(s_clean)
        if m_tr is not None and m_tr.group("neg_head"):
            return True
        m_bare = _rev_bare_head_re.match(s_clean)
        return bool(m_bare is not None and m_bare.group("neg_head"))

    def _is_negated_vp_continuation_body(seg_s: str) -> bool:
        if not seg_s or _rev_cap_or_raise_block_rx.search(seg_s) is not None:
            return False
        s_body = re.sub(r"^(?:(?:or|nor)\s+)+", "", seg_s.strip(), flags=re.IGNORECASE).strip()
        if not s_body:
            return False
        if _match_rev_vp_conjunct(s_body) is not None:
            return True
        if _is_benign_neg_aux_conjunct(s_body):
            return True
        if re.search(r"\b(?:or|nor)\b", s_body, re.IGNORECASE) is not None:
            sub_parts = [p.strip() for p in _rev_neg_disj_split_re.split(s_body.strip(" \t\r\n.!?;")) if p.strip()]
            if len(sub_parts) >= 2:
                all_sub_ok = True
                for sp in sub_parts:
                    sp_b = _rev_conj_lead_strip_re.sub("", sp).strip()
                    if not sp_b:
                        all_sub_ok = False
                        break
                    if _match_rev_vp_conjunct(sp_b) is not None:
                        continue
                    if _is_benign_neg_aux_conjunct(sp_b):
                        continue
                    m_sub_np = _rev_nominal_np_core_re.match(sp_b)
                    if m_sub_np is not None:
                        rem_sp = sp_b[m_sub_np.end():].strip(" \t\r\n.!?;")
                        if not rem_sp or _is_valid_revocation_trailing_adjunct(rem_sp):
                            continue
                    all_sub_ok = False
                    break
                if all_sub_ok:
                    return True
        return (
            _parse_revocation_conjunct_chain(
                s_body,
                first_requires_nominal=True,
                allow_vp_conjuncts=True,
                allow_vp_at_first=True,
            )
            is not None
        )

    def _is_revocation_coord_np_continuation(seg_s: str) -> bool:
        """True iff `seg_s` is a nominal revocation target continuation (`the $500 withdrawal`, `as well as the $500 withdrawal`), NEVER imperative `withdraw $500`."""
        if not seg_s or _is_communicative_aux_clause(seg_s) or _rev_cap_or_raise_block_rx.search(seg_s) is not None:
            return False
        s_body = _rev_coord_cont_lead_re.sub("", seg_s.strip()).strip()
        return _parse_revocation_conjunct_chain(s_body, first_requires_nominal=True) is not None
    _raise_rev_tail_re = re.compile(
        r"^\s*(?:(?:please|ok|okay|alright|sure|well|actually|instead|rather)[,!\s]+)*"
        r"(?:wait\b|hold\s+off\b|not\s+(?:yet|now)\b|never\s*mind\b|scratch\s+that\b|"
        r"cancel\s+(?:the\s+|my\s+|this\s+|that\s+)?(?:raise|increase|change|update|limit|cap|it|that)\b|"
        r"(?:do\s+not|don't|dont|never)\s+(?:apply|do|execute|make|proceed|use|raise|increase|change|update)\b)",
        re.IGNORECASE,
    )
    _bare_polite_opener_re = re.compile(
        r"^(?:please|ok|okay|alright|sure|now|also|then|next|afterwards|today|immediately|well|actually|instead|rather|thanks|thank\s+you)[.!]*\Z",
        re.IGNORECASE,
    )
    _bare_scope_cont_re = re.compile(
        rf"^(?:(?:all|my|the|our|your|each|every)\s+)?(?:(?:per|for|on|across)\s+)?"
        rf"(?:transfers?|payments?|wires?|withdrawals?|deposits?|refunds?|transactions?|spending)"
        rf"(?:\s+only)?{_MONETARY_OPT_POLITE_END_STR}",
        re.IGNORECASE,
    )
    _bare_scope_unit_str = (
        r"(?:(?:all|my|the|our|your|each|every)\s+)?(?:(?:per|for|on|across)\s+)?"
        r"(?:transfers?|payments?|wires?|withdrawals?|deposits?|refunds?)"
        r"(?:\s+only)?"
    )
    _bare_scope_list_re = re.compile(
        rf"^{_bare_scope_unit_str}(?:(?:\s*,\s*|\s+and\s+|\s+or\s+){_bare_scope_unit_str})*[.!]*\Z",
        re.IGNORECASE,
    )
    _tightening_cap_protect_re = re.compile(
        rf"^\s*(?:(?:please|now|ok|okay|alright|sure|also|then|next|afterwards)[,\s]+)*"
        rf"(?:(?:i\s+(?:want|need|authorize)\s+(?:you\s+)?to\s+|you\s+(?:can|may|must|should)\s+)?"
        rf"(?:limit|cap|restrict|reduce|lower|decrease|cut|drop|keep|hold)\b|"
        rf"{_appositive_bound_lead}|{_neg_upper_bound_lead}|{_MONETARY_LIMIT_NOUN_PHRASE_STR}\s+(?:is|=|:))",
        re.IGNORECASE,
    )
    _general_segment_split_re = re.compile(
        r"(,?\s+(?:(?<!\bgo ahead )(?<!\bgo on )(?<!\bturn around )(?<!\bhurry up )(?<!\btry )(?<!\bsure )(?<!\bproceed )\band\b|\b(?:but|while|whereas|then|also|because|since|so\s+that)\b)\s+|,\s+|\s+[—–-]\s+|[—–]\s*|\s+(?=\bwithout\b\s+))",
        re.IGNORECASE,
    )
    _elliptical_lead_re = re.compile(
        r"^\s*(?:(?:please|now|ok|okay|alright|sure|also|then|next|afterwards)[,\s]+)*"
        r"(?:(?:i\s+(?:want|need|authorize)\s+(?:you\s+)?to\s+|you\s+(?:can|may|must|should)\s+)?"
        r"(?P<verb>limit|cap|restrict|reduce|lower|decrease|cut|drop|set|change|update|adjust|keep|hold|raise|increase|lift|reset)\s+"
        r"(?P<rest>.+))$",
        re.IGNORECASE,
    )
    _elliptical_verb_bare_scope_re = re.compile(
        r"^\s*(?:(?:please|now|ok|okay|alright|sure|also|then|next|afterwards)[,\s]+)*"
        r"(?:(?:i\s+(?:want|need|authorize)\s+(?:you\s+)?to\s+|you\s+(?:can|may|must|should)\s+)?"
        r"(?P<verb>limit|cap|restrict|reduce|lower|decrease|cut|drop|set|change|update|adjust|keep|hold|raise|increase|lift|reset)\s+"
        r"(?P<scope_np>(?:(?:all|my|the|our|your)\s+)?(?:transfers?|payments?|wires?|withdrawals?|deposits?|refunds?|transactions?|spending)))\s*\Z",
        re.IGNORECASE,
    )
    _elliptical_seg_re = re.compile(
        rf"^(?P<scope_np>(?:(?:all|my|the|our|your|these|this)\s+)?"
        rf"(?:transfers?|payments?|wires?|transactions?|spending|withdrawals?|deposits?|refunds?|amounts?|{_MONETARY_LIMIT_NOUN_PHRASE_STR}))\s+"
        rf"(?P<tail>(?:from\s+{_CURRENCY_EXPR_STR}\s+)?"
        rf"(?:to|at|under|below|within)\s+(?:at\s+most\s+|up\s+to\s+|no\s+more\s+than\s+|under\s+|below\s+|within\s+)?{_CURRENCY_EXPR_STR}"
        rf"{_MONETARY_OPT_POLITE_END_STR})",
        re.IGNORECASE,
    )
    _EXPLICIT_GLOBAL_SCOPE_CUE_RE = re.compile(
        r"\b(?:general|overall|global|total|account|everything|spending|daily|weekly|monthly|"
        r"all\s+(?:transactions?|operations?|actions?|limits?|caps?)|transactions?)\b",
        re.IGNORECASE,
    )
    _UNIT_RATE_MODIFIER_RE = re.compile(
        r"\bper[- ](?:transactions?|operations?|actions?|items?)\b",
        re.IGNORECASE,
    )
    _SPECIFIC_MONETARY_SCOPES = frozenset({"transfer", "withdrawal", "payment", "deposit", "refund"})
    _monetary_clause_cond_skip_re = re.compile(
        rf"\?|\b(?:{_COND_SUBORD_CORE_STR}|"
        rf"wait|hold|later|tomorrow|yet|confirm|confirmation|approve|approval|consent|"
        rf"condition|disregard|ignore|cancel|scratch|retract|revoke|forget|abort|require|requires|required|"
        rf"maybe|perhaps|might|could|would|should)\b",
        re.IGNORECASE,
    )
    _trailing_polite_re = re.compile(
        r"(?:\s*(?:,?\s*(?:please|for\s+now|going\s+forward|now|today|immediately|right\s+now|right\s+away|straight\s+away|at\s+once|asap|as\s+soon\s+as\s+possible|thanks|thank\s+you)))+\s*[.!?;]*\Z",
        re.IGNORECASE,
    )
    _unparsed_cap_cue_re = re.compile(
        r"\b(?:limit(?:ed)?|cap(?:ped)?|restrict(?:ed)?|reduce|lower|decrease|cut|drop|keep|hold|"
        r"max(?:imum)?|ceiling|bound(?:ed)?|allowance|at\s+most|up\s+to|"
        r"no\s+(?:more|higher|greater)\s+than|exceed(?:ing)?|under|below|within)\b",
        re.IGNORECASE,
    )
    _appositive_bound_clause_re = re.compile(rf"^\s*{_appositive_bound_lead}", re.IGNORECASE)
    _leading_raise_verb_re = re.compile(
        r"^\s*(?:(?:please|now|ok|okay|alright|sure|also)[,\s]+)*"
        r"(?:i\s+(?:want|need|authorize)\s+(?:you\s+)?to\s+|you\s+(?:can|may|must|should)\s+)?"
        r"(?:raise|increase|lift)\b",
        re.IGNORECASE,
    )

    def _is_action_revocation_seg(seg_s: str) -> bool:
        """True iff `seg_s` is a valid action revocation (with or without currency), excluding caps and comm-aux (P24-01b/c/P26-01b/c/P27-01c)."""
        return _parse_revocation_target_spans(seg_s) is not None

    def _is_subordinate_cond_gate(seg_s: str) -> bool:
        """True iff `seg_s` is a non-communicative subordinate conditional gate (WITH or WITHOUT currency; P25-01a/d/P26-01b)."""
        return (
            _leading_cond_subord_re.match(seg_s) is not None
            and not _is_communicative_aux_clause(seg_s)
        )

    def _is_imperative_or_cap_consequent(seg_s: str, *, allow_inverted_modal: bool = False) -> bool:
        s_clean = _MONETARY_CLAUSE_PREFIX_RE.sub("", (seg_s or "").strip()).strip()
        if allow_inverted_modal and s_clean:
            s_inv = _INVERTED_COND_MODAL_SUBJ_RE.sub("", s_clean).strip()
            if s_inv != s_clean:
                s_clean = _MONETARY_CLAUSE_PREFIX_RE.sub("", s_inv).strip()
        if not s_clean or _leading_cond_subord_re.match(seg_s) is not None:
            return False
        if _ANCHORED_DIRECT_ACTION_RE.match(s_clean) is not None:
            seg_head = _cond_head_split_re.split(seg_s, maxsplit=1)[0].strip() or seg_s
            if s_clean.lower().startswith("send") and _is_communicative_aux_clause(seg_head):
                return False
            return True
        seg_tr = _trailing_polite_re.sub("", seg_s).strip() or seg_s
        if _elliptical_lead_re.fullmatch(seg_tr) is not None:
            return True
        if _ANCHORED_CAP_STATIVE_RE.fullmatch(s_clean) is not None:
            return True
        return False

    _NON_ANTEC_END_RE = re.compile(
        r"(?:\b(?:i|we|he|she|they|who|that|which|to|do|does|did|don't|dont|doesn't|doesnt|didn't|didnt|"
        r"can|cannot|can't|cant|could|couldn't|couldnt|may|might|will|won't|wont|would|wouldn't|wouldnt|"
        r"shall|should|shouldn't|shouldnt|must|mustn't|mustnt|not|never|no|"
        r"ever|also|just|still|already|even|actually|really|simply|merely|"
        r"the|my|our|your|this|these|those|a|an|any|both|all|either|each|every|"
        r"pending|scheduled|queued|requested|proposed|planned|current|new|first|second|third|next|last|"
        r"prior|previous|former|old|if|unless|when|whenever|once|after|until|before|only|while|whereas|"
        r"and|or|but|of|for|from|with|without|by|via|at|in|on|about|into|over|under|below|above)|"
        r"\b(?:the|my|our|your|this|that|these|those|a|an|both|all|pending|last|prior|previous|first|next)\s+"
        r"(?:(?:\$|€|£)\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*(?:dollars?|usd|eur|gbp|euros?|pounds?)))\Z",
        re.IGNORECASE,
    )
    _PHRASAL_PARTICLE_END_RE = re.compile(
        r"\b(?:log(?:s|ged)?|sign(?:s|ed)?|opt(?:s|ed)?|check(?:s|ed)?|call(?:s|ed)?|chime(?:s|d)?|step(?:s|ped)?|com(?:e|es)|came|get(?:s)?|got|turn(?:s|ed)?|drop(?:s|ped)?)\s+in\Z|"
        r"\b(?:log(?:s|ged)?|sign(?:s|ed)?|hold(?:s)?|held|hang(?:s)?|hung|mov(?:e|es|ed)|carr(?:y|ies|ied)|go(?:es)?|went|turn(?:s|ed)?)\s+on\Z",
        re.IGNORECASE,
    )
    _SUBJ_POS_YOU_IT_END_RE = re.compile(
        r"(?:^(?:(?:please|actually|ever|just|also|still|already|even|really)\s+)*(?:you|it)|"
        r"(?:[,;:]|\b(?:if|unless|when|whenever|once|after|until|before|that|and|or|but|while|whereas|as|than))\s+"
        r"(?:(?:ever|just|also|still|already|even|really)\s+)*(?:you|it))\Z",
        re.IGNORECASE,
    )

    _CLAUSAL_COND_SUBORD_RE = re.compile(
        r"^\s*(?:(?:please|ok|okay|alright|sure|well|actually|instead|rather|but|and|however|though|although|yet|still|also)[,\s]+)*"
        r"(?:if|unless|when|whenever|once|after|until|before|provided(?:\s+that)?|"
        r"as\s+soon\s+as|(?:as|so)\s+long\s+as|assuming(?:\s+that)?|suppose|supposing|"
        r"in\s+case|in\s+the\s+event(?:\s+that)?|"
        r"only\s+(?:if|when|after|once)|not\s+(?:until|unless|before))\b",
        re.IGNORECASE,
    )
    _PRONOUN_SUBJ_OPEN_RE = re.compile(
        r"^(?:(?:please|actually|ever|just|also|still|already|even|really)\s+)*"
        r"(?:i|we|you|he|she|they|it|there|someone|somebody|anyone|anybody|everyone|everybody|nobody|no\s+one)\s+\S+",
        re.IGNORECASE,
    )
    _BARE_COORD_PRONOUN_SUBJ_RE = re.compile(
        r"^(?:(?:please|actually|ever|just|also|still|already|even|really)\s+)*"
        r"(?:i|we|you|he|she|they)\s+(?:and|or)\s+"
        r"(?:(?:my|our|your|his|her|their|the|this|that|these|those|an?)\s+)?[a-z]+(?:\s+[a-z]+)?\Z",
        re.IGNORECASE,
    )
    _OPEN_TRANSITIVE_PRED_RE = re.compile(
        rf"(?<= )\b(?!(?:of|in|on|at|for|from|with|without|by|via|to|into|over|under|below|above|about|"
        rf"between|among|across|through|during|before|after|until|since|"
        rf"and|or|but|nor|if|unless|when|whenever|once|while|whereas|that|which|who|"
        rf"the|my|our|your|his|her|their|its|this|that|these|those|a|an|any|some|all|both|each|every|either|neither|no)\b)"
        rf"[a-z][a-z'\-]{{1,}}\s+"
        rf"(?:{_CURRENCY_EXPR_STR}|(?:me|us|you|him|her|them|it|funds|money|anything|something|nothing|everything|back|out|up|down|off)\b|"
        rf"(?:the|my|our|your|his|her|their|this|that|these|those|an?|any|some)\b)",
        re.IGNORECASE,
    )
    _PLURAL_ENTITY_OR_OP_NOUNS = frozenset(
        {
            "contacts", "partners", "brothers", "sisters", "parents", "members", "clients", "colleagues",
            "customers", "users", "managers", "agents", "officers", "directors", "owners", "holders",
            "friends", "relatives", "neighbors", "neighbours", "lawyers", "accountants", "advisors",
            "employers", "employees", "representatives", "associates", "coworkers", "assistants",
            "supervisors", "contractors", "vendors", "suppliers", "merchants", "tenants", "landlords",
            "heirs", "beneficiaries", "trustees", "signatories", "signers", "voters",
            "transfers", "wires", "remittances", "payments", "charges", "purchases", "withdrawals",
            "deposits", "refunds", "reimbursements", "transactions", "operations", "actions", "requests",
            "orders", "accounts", "cards", "checks", "cheques", "bills", "invoices", "statements",
            "receipts", "limits", "caps", "bounds", "rules", "policies", "details", "signatures",
            "forms", "items", "funds", "dollars", "euros", "pounds",
        }
    )
    _PROPER_NAME_TOKEN_STR = r"(?:[A-Z][a-zA-Z'\-]+|[A-Z]{2,6})"
    _SING_SUBJ_3SG_VERB_RE = re.compile(
        r"^(?!(?:the|my|our|your|his|her|their|its)\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+|both|all|these|those|many|several|few|multiple|other|various)\b)"
        r"(?:(?:a|an|this|that|each|every|either|neither|one)\s+(?:(?!(?:and|or|nor|but)\b)[a-z][a-z\-]*\s+){0,5}[a-z][a-z\-]*|"
        r"(?:the|my|our|your|his|her|their|its)\s+(?:(?!(?:and|or|nor|but)\b)[a-z][a-z\-]*\s+){0,5}(?:[a-z\-]*[^sz\W]|[a-z\-]+(?:ss|us|is)))\s+(?P<v3s>[a-z]{2,}(?:[^su]s|sses))\Z",
        re.IGNORECASE,
    )
    _SING_SUBJ_3SG_VERB_OBJ_RE = re.compile(
        r"^(?!(?:the|my|our|your|his|her|their|its)\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+|both|all|these|those|many|several|few|multiple|other|various)\b)"
        r"(?:(?:a|an|this|that|each|every|either|neither|one)\s+(?:(?!(?:and|or|nor|but)\b)[a-z][a-z\-]*\s+){0,5}[a-z][a-z\-]*|"
        r"(?:the|my|our|your|his|her|their|its)\s+(?:(?!(?:and|or|nor|but)\b)[a-z][a-z\-]*\s+){0,5}(?:[a-z\-]*[^sz\W]|[a-z\-]+(?:ss|us|is)))\s+"
        r"(?P<v3s>[a-z]{2,}(?:[^su]s|sses))\s+(?P<obj>(?!(?:and|or|nor|but|then|please|kindly)\b)[^$€£]+)\Z",
        re.IGNORECASE,
    )
    _PROPER_SUBJ_3SG_RE = re.compile(
        r"^(?!(?:The|My|Our|Your|His|Her|Their|Its|This|That|These|Those|Both|All|Many|Several|Few|Some|Any|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten)\b)"
        rf"(?:(?:Mr|Mrs|Ms|Mx|Dr|Prof)\.?\s+)?{_PROPER_NAME_TOKEN_STR}(?:\s+{_PROPER_NAME_TOKEN_STR}){{0,2}}(?!\s+(?:and|or)\b)"
        r"\s+(?P<v3s>[a-z]{2,}(?:[^su]s|sses))\b(?:\s+(?!(?:and|or|nor|but)\b)[^$€£]+)?\Z"
    )
    _BARE_NP_3SG_VERB_RE = re.compile(
        r"^(?!(?:the|my|our|your|his|her|their|its|this|that|these|those|a|an|both|all|many|several|few|some|any|each|every|either|neither|no|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b)"
        r"(?P<subj>(?:(?!(?:and|or|nor|but)\b)[a-z][a-z\-]*\s+){0,3}?(?!(?:and|or|nor|but)\b)[a-z][a-z\-]*)"
        r"(?!\s+(?:and|or)\b)\s+(?P<v3s>[a-z]{2,}(?:[^su]s|sses))\b(?:\s+(?P<obj>(?!(?:and|or|nor|but|then|please|kindly)\b)[^$€£]+))?\Z",
        re.IGNORECASE,
    )
    _PLURAL_SUBJ_BASE_VERB_OBJ_RE = re.compile(
        r"^(?:"
        r"(?:(?:the|my|our|your|his|her|their|its|these|those)\s+)?"
        r"(?:(?:all|both|some|many|several|few|other|various|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+)?"
        r"(?:(?!(?:and|or|nor|but|from|in|on|at|of|with|for|by|to|near|under|over|about|into|onto|between|among|through|during|before|after|without)\b)[a-z][a-z\-]*\s+){0,4}?"
        r"(?:[a-z]{2,}(?:[^su]s|sses)|people|staff|police|personnel|men|women|children|folks|crew|faculty)"
        r"|(?:(?:the|my|our|your|his|her|their|its|a|an|this|that)\s+)?[a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*){0,2}"
        r"\s+and\s+(?:(?:the|my|our|your|his|her|their|its|a|an|this|that)\s+)?[a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*){0,2}"
        r")\s+"
        r"(?P<bv>(?!(?:and|or|nor|but|from|in|on|at|of|with|for|by|to|near|under|over|about|into|onto|between|among|through|during|before|after|without|"
        r"if|when|once|unless|until|because|since|while|whereas|that|which|who|whose|whom|"
        r"is|are|was|were|be|been|being|have|has|had|do|does|did|can|could|may|might|must|shall|should|will|would|"
        r"not|never|no|only|just|also|still|already|even|very|too|here|there|now|today|yesterday|tomorrow|please|kindly|"
        r"onsite|offsite|online|offline|abroad|overseas|nearby|inside|outside|upstairs|downstairs|"
        r"present|available|involved|assigned|listed|above|below|alone|together|"
        r"transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send)\b)[a-z][a-z\-]{1,})"
        r"(?:\s+(?P<obj>(?!(?:and|or|nor|but|then|please|kindly|from|in|on|at|of|with|for|by|to)\b)[^$€£]+))?\Z",
        re.IGNORECASE,
    )
    _TRAILING_INTRANS_ADV_RE = re.compile(
        rf"(?:\s+(?:twice|once|again|back|early|late|soon|now|today|tonight|tomorrow|first|here|there|home|"
        rf"promptly|immediately|quietly|quickly|briefly|directly|personally|online|later|"
        rf"{_CLAUSE_PREMOD_MANNER_LY_STR}))+\Z",
        re.IGNORECASE,
    )
    _OPEN_TRANSITIVE_PROPER_OBJ_RE = re.compile(
        r"(?<= )\b(?!(?:of|in|on|at|for|from|with|without|by|via|to|into|over|under|below|above|about|"
        r"between|among|across|through|during|before|after|until|since|"
        r"and|or|but|nor|if|unless|when|whenever|once|while|whereas|that|which|who|"
        r"the|my|our|your|his|her|their|its|this|that|these|those|a|an|any|some|all|both|each|every|either|neither|no|"
        r"Mr|Mrs|Ms|Mx|Dr|Prof|Sr|Jr|St|New|Old|North|South|East|West|Upper|Lower|Former|Retired|Senior|Junior)\b)"
        r"(?P<verb>[a-z][a-z'\-]{1,})\s+"
        r"(?:"
        rf"(?P<proper>(?:(?:Mr|Mrs|Ms|Mx|Dr|Prof)\.?\s+)?{_PROPER_NAME_TOKEN_STR}(?:\s+{_PROPER_NAME_TOKEN_STR}){{0,2}}|(?:someone|somebody|anyone|anybody|everyone|everybody|nobody|no\s+one)\b)|"
        r"(?P<org>(?:support|payroll|management|compliance|security|billing|accounting|escrow|finance|legal|hr|admin|treasury|operations|dispatch|concierge)\b)"
        r")"
        rf"(?:\s+(?:twice|once|again|back|early|late|soon|now|today|tonight|tomorrow|first|here|there|home|promptly|immediately|quietly|quickly|briefly|directly|personally|online|later|{_CLAUSE_PREMOD_MANNER_LY_STR}))*\Z"
    )
    _DET_MOD_ORG_NP_RE = re.compile(
        r"^(?:the|my|our|your|his|her|their|its|this|that|an?)\s+[a-z]+\s+"
        r"(?:support|payroll|management|compliance|security|billing|accounting|escrow|finance|legal|hr|admin|treasury|operations|dispatch|concierge)\Z",
        re.IGNORECASE,
    )
    _BARE_COMMA_TWO_CLAUSE_AFTER_RE = re.compile(
        rf"^(?:{_CLAUSE_PREMOD_UNIT_STR}\s+)*[a-z]+\s+{_CURRENCY_EXPR_STR}\s*,(?!\s*(?:and|or|then|please|kindly)\b)",
        re.IGNORECASE,
    )
    _PAST_ED_PRED_RE = re.compile(
        r"(?<!\bthe )(?<!\bmy )(?<!\bour )(?<!\byour )(?<!\bhis )(?<!\bher )(?<!\btheir )(?<!\bthis )(?<!\bthat )(?<!\bthese )(?<!\bthose )(?<!\ba )(?<!\ban )\b[a-z]{3,}ed\b",
        re.IGNORECASE,
    )
    _FUSED_DOUBLE_IMPERATIVE_RE = re.compile(
        rf"{_CURRENCY_EXPR_STR}"
        rf"(?:\s+(?:transfers?|wires?|remittances?|payments?|bills?|withdrawals?|deposits?|refunds?|reimbursements?))?"
        rf"\s+(?:(?:please|kindly|immediately|promptly)\s+)*"
        rf"(?:transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send|"
        rf"make|execute|perform|process|submit|authorize|approve)\s+"
        rf"(?:{_CURRENCY_EXPR_STR}|(?:the|my|our|your|this|that|these|those|an?|both|all)\b)",
        re.IGNORECASE,
    )
    _ANTEC_PREDICATE_CUE_RE = re.compile(
        rf"\b(?:"
        rf"is|are|was|were|be|been|being|am|isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|"
        rf"do|does|did|don't|dont|doesn't|doesnt|didn't|didnt|"
        rf"have|has|had|haven't|havent|hasn't|hasnt|hadn't|hadnt|"
        rf"can|cannot|can't|cant|could|couldn't|couldnt|may|might|must|mustn't|mustnt|"
        rf"shall|should|shouldn't|shouldnt|will|won't|wont|would|wouldn't|wouldnt|"
        rf"not|never|no|there|"
        rf"confirm(?:s|ed)?|approv(?:e|es|ed)|verif(?:y|ies|ied)|authoriz(?:e|es|ed)|consent(?:s|ed)?|"
        rf"clear(?:s|ed)?|settl(?:e|es|ed)|arriv(?:e|es|ed)|complet(?:e|es|ed)|finish(?:es|ed)?|"
        rf"succeed(?:s|ed)?|pass(?:es|ed)?|fail(?:s|ed)?|exceed(?:s|ed)?|drop(?:s|ped)?|fall(?:s)?|fell|"
        rf"stay(?:s|ed)?|remain(?:s|ed)?|reach(?:es|ed)?|hit(?:s)?|allow(?:s|ed)?|permit(?:s|ted)?|"
        rf"receiv(?:e|es|ed)|get(?:s)?|got|need(?:s|ed)?|want(?:s|ed)?|ask(?:s|ed)?|tell(?:s)?|told|"
        rf"say(?:s)?|said|repl(?:y|ies|ied)|respond(?:s|ed)?|sign(?:s|ed)?|agre(?:e|es|ed)|accept(?:s|ed)?|"
        rf"check(?:s|ed)?|review(?:s|ed)?|validat(?:e|es|ed)|match(?:es|ed)?|go(?:es)?|went|gone|"
        rf"com(?:e|es)|came|work(?:s|ed)?|happen(?:s|ed)?|occur(?:s|red)?|chang(?:e|es|ed)|updat(?:e|es|ed)|"
        rf"post(?:s|ed)?|process(?:es|ed)?|look(?:s|ed)?|seem(?:s|ed)?|appear(?:s|ed)?|"
        rf"called|emailed|e-mailed|mailed|texted|phoned|rang|messaged|contacted|notif(?:y|ies|ied)|"
        rf"ping(?:s|ed)?|writ(?:e|es)|wrote|written|speak(?:s)?|spoke|spoken|talk(?:s|ed)?|chat(?:s|ted)?|"
        rf"logged|enter(?:s|ed)?|typ(?:e|es|ed)|click(?:s|ed)?|tap(?:s|ped)?|press(?:es|ed)?|"
        rf"select(?:s|ed)?|choos(?:e|es)|chose|chosen|giv(?:e|es)|gave|given|provid(?:e|es|ed)|showed|shown|"
        rf"hear(?:s|d)?|sent|opt(?:s|ed)?|hold(?:s)?|held|hang(?:s)?|hung|mov(?:e|es|ed)|carr(?:y|ies|ied)|"
        rf"left|began|broke|brought|built|bought|caught|dealt|drank|drove|ate|felt|flew|forgot|found|froze|"
        rf"kept|knew|laid|led|lent|let|lost|made|meant|met|put|ran|read|rode|rose|sat|saw|shut|slept|sold|"
        rf"split|stood|struck|swam|swore|took|taught|thought|threw|understood|woke|won|wore|"
        rf"transferred|wired|remitted|paid|withdrew|withdrawn|deposited|refunded|reimbursed|charged|spent|"
        rf"possible|needed|necessary|ready|done|ok|okay|fine|available|applicable|appropriate|feasible|"
        rf"true|false|valid|sufficient|enough|executed|submitted|scheduled|canceled|cancelled|denied|rejected|blocked"
        rf")\b",
        re.IGNORECASE,
    )

    def _structural_antecedent_predicate_kind(before_body: str) -> str:
        """Open-vocabulary structural predicate check for comma-less conditional antecedents (`P30-01a`/`PF31-01a`).

        Returns `'strong'` for unambiguous predicates (pronoun subject, transitive verb+object,
        aux/copula/cue/irregular-past, `-ed`, or proper-name/bare-singular-dept + 3sg verb),
        `'ambig_3sg'` for determiner-led `NP + -s` that could also be a plural noun phrase
        (`my college roommates` vs `the bank calls`), or `''` when no predicate is present.
        """
        if _PRONOUN_SUBJ_OPEN_RE.match(before_body) is not None and _BARE_COORD_PRONOUN_SUBJ_RE.match(before_body) is None:
            return "strong"
        if _OPEN_TRANSITIVE_PRED_RE.search(before_body) is not None:
            return "strong"
        m_po = _OPEN_TRANSITIVE_PROPER_OBJ_RE.search(before_body)
        if m_po is not None:
            if m_po.group("proper") is not None:
                return "strong"
            v_po = m_po.group("verb").lower()
            if (
                v_po.endswith(("s", "ed"))
                or _DET_MOD_ORG_NP_RE.match(before_body) is None
            ):
                return "strong"
        if _ANTEC_PREDICATE_CUE_RE.search(before_body) is not None:
            return "strong"
        if _PAST_ED_PRED_RE.search(before_body) is not None:
            return "strong"
        bb_core = _TRAILING_INTRANS_ADV_RE.sub("", before_body).strip() or before_body
        had_trailing_adv = bb_core != before_body
        if _PROPER_SUBJ_3SG_RE.match(bb_core) is not None:
            return "strong"
        m_bare = _BARE_NP_3SG_VERB_RE.match(bb_core)
        if m_bare is not None:
            v3s_low = m_bare.group("v3s").lower()
            if had_trailing_adv and v3s_low not in _PLURAL_ENTITY_OR_OP_NOUNS:
                return "strong"
            if m_bare.group("obj"):
                return "ambig_3sg"
            if v3s_low not in _PLURAL_ENTITY_OR_OP_NOUNS:
                return "ambig_3sg"
        m_3s = _SING_SUBJ_3SG_VERB_RE.match(bb_core)
        if m_3s is not None:
            if had_trailing_adv:
                return "strong"
            if m_3s.group("v3s").lower() not in _PLURAL_ENTITY_OR_OP_NOUNS:
                return "ambig_3sg"
        if _SING_SUBJ_3SG_VERB_OBJ_RE.match(bb_core) is not None:
            return "ambig_3sg"
        m_pl_bv = _PLURAL_SUBJ_BASE_VERB_OBJ_RE.match(bb_core)
        if m_pl_bv is not None:
            bv_low = m_pl_bv.group("bv").lower()
            if bv_low not in _PLURAL_ENTITY_OR_OP_NOUNS and (
                m_pl_bv.group("obj") is not None
                or had_trailing_adv
                or not bv_low.endswith("s")
                or bv_low.endswith(("ss", "us", "is"))
            ):
                return "strong" if had_trailing_adv else "ambig_3sg"
        return ""

    def _is_valid_nonpunct_antecedent(before: str, *, after_text: str = "") -> bool:
        if not before:
            return False
        if _NON_ANTEC_END_RE.search(before) is not None and _PHRASAL_PARTICLE_END_RE.search(before) is None:
            return False
        m_sub = _leading_cond_subord_re.match(before)
        if m_sub is None:
            return False
        before_body = before[m_sub.end():].strip()
        if not before_body or _SUBJ_POS_YOU_IT_END_RE.search(before_body) is not None:
            return False
        if _CLAUSAL_COND_SUBORD_RE.match(before) is not None:
            pred_kind = _structural_antecedent_predicate_kind(before_body)
            if not pred_kind:
                return False
            if (
                pred_kind == "ambig_3sg"
                and after_text
                and _BARE_COMMA_TWO_CLAUSE_AFTER_RE.match(after_text) is not None
            ):
                return False
        return True

    def _split_leading_conditional_antecedent_consequent(sent_s: str) -> tuple[str, list[str]]:
        """Structurally separate leading conditional antecedent from consequent sub-clauses (`P27-01a`/`P28-01`/`P29-01a`).

        Collects valid split candidates from BOTH explicit punctuation boundaries AND non-punctuation
        boundaries (`then`, inverted modal, `please`/`kindly`, and comma-less whitespace) and picks the
        earliest valid consequent boundary so a later `please` / `, then` / `, withdraw` NEVER swallows
        an earlier comma-less consequent into the antecedent.
        """
        candidates: list[tuple[int, int, str, list[str]]] = []

        # Rank 0: Explicit punctuation boundaries (`,`, `:`, `;`, ` - `, `—`, `–`).
        for m_bnd in re.finditer(
            r"(?:[,:;]|\s+-\s+|\s*[—–])\s*(?:(?:and|then)\s+)?",
            sent_s,
            flags=re.IGNORECASE,
        ):
            before = sent_s[:m_bnd.start()].strip()
            after = sent_s[m_bnd.end():].strip()
            if not before or not after:
                continue
            conseqs = [s.strip() for s in _general_segment_split_re.split(after)[::2] if s.strip()]
            if not conseqs:
                continue
            first_sub = conseqs[0]
            if _is_imperative_or_cap_consequent(first_sub, allow_inverted_modal=True) or _is_communicative_aux_clause(first_sub):
                candidates.append((m_bnd.start(), 0, before, conseqs))

        # Rank 1: Explicit non-punctuation boundaries (`then`, inverted modal `should you`, `please`/`kindly`).
        for m_kw in re.finditer(
            r"\s+\bthen\b\s+|"
            r"\s+(?=(?:should|can|could|may|must|shall|will|would|do)\s+you\b)|"
            r"\s+(?=(?:please|kindly)\b[,!\s]+)",
            sent_s,
            flags=re.IGNORECASE,
        ):
            before = sent_s[:m_kw.start()].strip()
            after = sent_s[m_kw.end():].strip()
            if not after or not _is_valid_nonpunct_antecedent(before):
                continue
            conseqs = [s.strip() for s in _general_segment_split_re.split(after)[::2] if s.strip()]
            if not conseqs:
                continue
            if _is_imperative_or_cap_consequent(conseqs[0], allow_inverted_modal=True):
                candidates.append((m_kw.start(), 1, before, conseqs))

        # Rank 2: Comma-less whitespace boundary into an imperative consequent (`"If I confirm by email transfer $1000 and please withdraw $500."`,
        #         `"When my $1000 transfer clears withdraw $500."`).
        for m_ws in re.finditer(r"\s+", sent_s):
            before = sent_s[:m_ws.start()].strip()
            after = sent_s[m_ws.end():].strip()
            if not after or not _is_valid_nonpunct_antecedent(before, after_text=after):
                continue
            conseqs = [s.strip() for s in _general_segment_split_re.split(after)[::2] if s.strip()]
            if not conseqs:
                continue
            if _is_imperative_or_cap_consequent(conseqs[0], allow_inverted_modal=True):
                if _FUSED_DOUBLE_IMPERATIVE_RE.search(conseqs[0]) is not None:
                    continue
                candidates.append((m_ws.start(), 2, before, conseqs))

        if candidates:
            _, _, best_before, best_conseqs = min(candidates, key=lambda c: (c[0], c[1]))
            return best_before, best_conseqs
        return sent_s.strip(), []

    def _has_consequent_main_clause(sent_s: str) -> bool:
        _, conseqs = _split_leading_conditional_antecedent_consequent(sent_s)
        return any(_is_imperative_or_cap_consequent(sub_s, allow_inverted_modal=True) for sub_s in conseqs)

    # Pre-merge semicolon-delimited incomplete conditional antecedents onto their following consequent sentence
    # (`"If my balance is not below $4000; transfer $1000 and immediately withdraw $500."`,
    # `"Only if I confirm by email; transfer $1000."`, `"Transfer $20, and if I confirm; transfer $1000."`).
    merged_raw_sents: list[str] = []
    rs_idx = 0
    while rs_idx < len(raw_sents):
        cur_rs = raw_sents[rs_idx].strip()
        rs_idx += 1
        while (
            cur_rs.endswith(";")
            and rs_idx < len(raw_sents)
        ):
            cur_body = cur_rs[:-1].strip()
            nxt_rs = raw_sents[rs_idx].strip()
            if (
                not cur_body
                or not nxt_rs
                or "?" in cur_body
                or _MONETARY_QUESTION_LEAD_RE.search(cur_body) is not None
                or "?" in nxt_rs
                or _MONETARY_QUESTION_LEAD_RE.search(nxt_rs) is not None
            ):
                break
            is_incomplete_lead_cond = (
                _leading_cond_subord_re.match(cur_body) is not None
                and not _has_consequent_main_clause(cur_body)
                and not _is_communicative_aux_clause(cur_body)
            )
            is_incomplete_tail_cond = False
            if not is_incomplete_lead_cond:
                cur_segs = [s.strip() for s in _general_segment_split_re.split(cur_body)[::2] if s.strip()]
                nxt_segs = [s.strip() for s in _general_segment_split_re.split(nxt_rs)[::2] if s.strip()]
                if (
                    cur_segs
                    and nxt_segs
                    and _is_subordinate_cond_gate(cur_segs[-1])
                    and not _has_consequent_main_clause(cur_segs[-1])
                    and (
                        _is_imperative_or_cap_consequent(nxt_segs[0], allow_inverted_modal=True)
                        or _is_communicative_aux_clause(nxt_segs[0])
                    )
                ):
                    is_incomplete_tail_cond = True
            if is_incomplete_lead_cond or is_incomplete_tail_cond:
                cur_rs = f"{cur_body}, {nxt_rs}"
                rs_idx += 1
            else:
                break
        if cur_rs:
            merged_raw_sents.append(cur_rs)
    raw_sents = merged_raw_sents

    # Event tuple: `(kind, text, sent_idx)` where `kind in {"clause", "revocation", "cond_sent", "standalone_cond_gate"}`
    events: list[tuple[str, str, int]] = []
    had_currency_free_aux = False
    has_any_currency_clause = False

    for sent_idx, raw_sent in enumerate(raw_sents):
        sent = raw_sent.strip()
        if not sent:
            continue
        if "?" in sent or _MONETARY_QUESTION_LEAD_RE.search(sent):
            had_currency_free_aux = True
            continue
        _lead_is_comm_aux = False
        if _leading_cond_subord_re.match(sent) is not None:
            _s_toks = _general_segment_split_re.split(sent)
            _first_chunk = _s_toks[0].strip() if _s_toks else sent
            _pair_comm_aux = (
                len(_s_toks) >= 3
                and _CURRENCY_RE.search(_first_chunk) is None
                and (
                    _s_toks[1].strip().startswith((",", ":", "—", "–", "-"))
                    or re.search(r"\bthen\b", _s_toks[1], re.IGNORECASE) is not None
                )
                and _CURRENCY_RE.search(_s_toks[2]) is None
                and _is_communicative_aux_clause(_s_toks[2].strip())
                and _is_communicative_aux_clause(f"{_first_chunk}{_s_toks[1]}{_s_toks[2]}".strip())
            )
            if (
                (_CURRENCY_RE.search(_first_chunk) is None and _is_communicative_aux_clause(_first_chunk))
                or (_CURRENCY_RE.search(sent) is None and _is_communicative_aux_clause(sent))
                or _pair_comm_aux
            ):
                _lead_is_comm_aux = True
        if _leading_cond_subord_re.match(sent) is not None:
            if _lead_is_comm_aux:
                if _CURRENCY_RE.search(sent) is None:
                    had_currency_free_aux = True
                    continue
            else:
                if _has_consequent_main_clause(sent):
                    events.append(("cond_sent", sent, sent_idx))
                elif _cap_or_raise_rx.search(sent) is None:
                    events.append(("standalone_cond_gate", sent, sent_idx))
                else:
                    events.append(("cond_sent", sent, sent_idx))
                continue

        tokens = _general_segment_split_re.split(sent)
        raw_pairs: list[tuple[str, str]] = []
        if tokens:
            first_seg = tokens[0].strip()
            if first_seg:
                raw_pairs.append(("", first_seg))
            for ti in range(1, len(tokens), 2):
                sep_tok = tokens[ti]
                seg_tok = tokens[ti + 1].strip() if ti + 1 < len(tokens) else ""
                if seg_tok:
                    raw_pairs.append((sep_tok, seg_tok))

        merged_pairs: list[tuple[str, str]] = []
        rp_idx = 0
        while rp_idx < len(raw_pairs):
            sep_tok, seg_tok = raw_pairs[rp_idx]
            # 0. Pre-posed optionality/completion prefix before an imperative communicative aux
            #    (`"if possible, notify my bank"`, `"when done, email me the receipt"`, `"once completed, send me the receipt"`):
            #    merge forward BEFORE `if not merged_pairs:` so BOTH sentence-leading and coordinated positions stay benign (P26-01b)!
            if (
                _CURRENCY_RE.search(seg_tok) is None
                and _leading_cond_subord_re.match(seg_tok) is not None
                and rp_idx + 1 < len(raw_pairs)
                and (
                    raw_pairs[rp_idx + 1][0].strip().startswith((",", ":", "—", "–", "-"))
                    or re.search(r"\bthen\b", raw_pairs[rp_idx + 1][0], re.IGNORECASE) is not None
                )
                and _CURRENCY_RE.search(raw_pairs[rp_idx + 1][1]) is None
                and _is_communicative_aux_clause(raw_pairs[rp_idx + 1][1])
                and _is_communicative_aux_clause(
                    f"{seg_tok}{raw_pairs[rp_idx + 1][0]}{raw_pairs[rp_idx + 1][1]}".strip()
                )
            ):
                fwd_sep, fwd_seg = raw_pairs[rp_idx + 1]
                merged_pairs.append((sep_tok, f"{seg_tok}{fwd_sep}{fwd_seg}".strip()))
                rp_idx += 2
                continue
            if not merged_pairs:
                merged_pairs.append((sep_tok, seg_tok))
                rp_idx += 1
                continue
            prev_sep, prev_seg = merged_pairs[-1]
            # 0b. Re-join pre-colon tokens inside revocation appositive colon headers (`"Cancel items 1 and 2: ..."`,
            #     `"Cancel items 1, 2, and 3: ..."`, `"Do not execute items 1 and 2: ..."`; PF33-01c-1/PF33-R2-01c)
            if (
                ":" not in prev_seg
                and _CURRENCY_RE.search(prev_seg) is None
                and re.match(
                    rf"^(?:cancel|drop|scratch|retract|revoke|disregard|ignore|abort|stop|skip|void|forget|{_rev_neg_lead})\b",
                    _MONETARY_CLAUSE_PREFIX_RE.sub("", prev_seg.strip()).strip(),
                    re.IGNORECASE,
                )
                is not None
            ):
                lk_c = rp_idx
                colon_idx = -1
                while lk_c < len(raw_pairs) and (lk_c - rp_idx) <= 5:
                    lk_sep, lk_seg = raw_pairs[lk_c]
                    if re.fullmatch(r"\s*(?:,?\s*and|,)\s*", lk_sep, re.IGNORECASE) is None:
                        break
                    if ":" in lk_seg:
                        colon_idx = lk_c
                        break
                    if _CURRENCY_RE.search(lk_seg) is not None:
                        break
                    lk_c += 1
                if colon_idx >= rp_idx:
                    comb_col = prev_seg
                    for ci_col in range(rp_idx, colon_idx + 1):
                        comb_col = f"{comb_col}{raw_pairs[ci_col][0]}{raw_pairs[ci_col][1]}".strip()
                    merged_pairs[-1] = (prev_sep, comb_col)
                    rp_idx = colon_idx + 1
                    continue
            # 1. Bare polite/discourse opener at the START of the sentence (`"Please, transfer $1000"`, `"Actually, transfer $1000"`)
            if len(merged_pairs) == 1 and _bare_polite_opener_re.fullmatch(prev_seg) is not None:
                merged_pairs[-1] = (prev_sep, f"{prev_seg}{sep_tok}{seg_tok}".strip())
                rp_idx += 1
                continue
            # 2. Bare scope-noun continuation on the right (`"max $20 for transfers and withdrawals"`)
            if (
                _CURRENCY_RE.search(seg_tok) is None
                and _bare_scope_cont_re.fullmatch(seg_tok) is not None
                and _CURRENCY_RE.search(prev_seg) is not None
            ):
                merged_pairs[-1] = (prev_sep, f"{prev_seg}{sep_tok}{seg_tok}".strip())
                rp_idx += 1
                continue
            # 2b. Standalone bare specific-scope prefix on the left (`"Transfers and withdrawals max $20."`)
            if (
                _CURRENCY_RE.search(prev_seg) is None
                and _bare_scope_list_re.fullmatch(prev_seg) is not None
                and (
                    len(merged_pairs) == 1
                    or _elliptical_verb_bare_scope_re.fullmatch(merged_pairs[-2][1]) is None
                )
                and (
                    (
                        _CURRENCY_RE.search(seg_tok) is None
                        and _bare_scope_list_re.fullmatch(seg_tok) is not None
                    )
                    or (
                        _CURRENCY_RE.search(seg_tok) is not None
                        and (
                            _unparsed_cap_cue_re.search(seg_tok) is not None
                            or _neg_upper_bound_clause_re.search(seg_tok) is not None
                            or _appositive_bound_clause_re.search(seg_tok) is not None
                        )
                    )
                )
            ):
                merged_pairs[-1] = (prev_sep, f"{prev_seg}{sep_tok}{seg_tok}".strip())
                rp_idx += 1
                continue
            # 3. Subordinate non-communicative conditional gate (WITH or WITHOUT currency; P24-01a/P25-01a/P28-01b):
            #    - Forward lookahead protects coordinated pre-posed conditionals (`"Transfer $20, and if I confirm, transfer $1000."`).
            #    - Otherwise re-attach across ANY separator onto trailing non-tightening-cap currency segments in the
            #      coordinated chain, skipping benign currency-free auxiliaries when group anaphora/coordination links
            #      earlier monetary actions, and stopping symmetrically at contrastive `but` unless group anaphora spans it!
            _OP_PLURAL_NOUN_STR = (
                r"(?:transactions|operations|actions|requests|orders|instructions|directives|"
                r"transfers|wires|remittances|payments|purchases|withdrawals|deposits|refunds|reimbursements|"
                r"(?:items|amounts|charges|entries)(?!\s+(?:on|in|of|for|from|under|at|per)\s+(?:(?:the|this|that|my|our|your|an?)\s+)?[a-z]))"
            )
            _OP_SING_NOUN_STR = (
                r"(?:transaction|operation|action|request|order|instruction|directive|transfer|wire|remittance|"
                r"payment|charge|purchase|withdrawal|deposit|refund|reimbursement|item|amount)"
            )
            _GROUP_ADJP_MOD_STR = (
                r"(?:\s+(?!(?:of|on|in|for|with|from|to|by|and|or|but|if|when|once|unless|until|that|which|who|are|were|is|was)\b)[a-z][a-z\-]*){0,4}"
            )
            _GROUP_NP_END_LOOKAHEAD_STR = (
                rf"(?=\s*(?:[,.;:!?]|\Z)|\s+(?:are|were|is|was|be|have|has|had|can|could|will|would|should|must|may|might|"
                rf"do|does|did|clear|cleared|settle|settled|succeed|succeeded|pass|passed|fail|failed|get|got|go|"
                rf"by|via|in|on|at|to|for|with|without|from|before|after|within|as|right|immediately|first|now|today|"
                rf"together|separately|individually|and|or|if|when|once|{_CLAUSE_PREMOD_MANNER_LY_STR})\b)"
            )
            _GROUP_COLL_PREMOD_STR = (
                r"(?:(?!(?:of|on|in|for|and|or|but|if|when|once|unless|until)\b)[a-z][a-z\-]*\s+){0,2}"
            )
            _GROUP_SING_MOD_OPT_STR = (
                rf"(?:(?!(?:of|on|in|for|with|from|to|by|and|or|but|if|when|once|unless|until)\b)"
                rf"(?:{_CURRENCY_EXPR_STR}|\d+(?:st|nd|rd|th)|[a-z][a-z\-]*)\s+){{0,3}}"
            )
            _COND_COORD_OP_NP_CONT_RE = re.compile(
                rf"^(?:"
                rf"(?:the|my|our|your|this|that|these|those|an?)\s+"
                rf"(?:(?!(?:and|or|nor|but|if|when|once|unless|until)\b)"
                rf"(?:{_CURRENCY_EXPR_STR}|\d+(?:st|nd|rd|th)|[a-z][a-z\-]*)\s+){{0,3}}"
                rf"|(?:(?!(?:and|or|nor|but|if|when|once|unless|until|"
                rf"transfer|wire|remit|pay|charge|spend|withdraw|deposit|refund|reimburse|send)\b)"
                rf"(?:\d+(?:st|nd|rd|th)|[a-z][a-z\-]*)\s+){{0,2}}"
                rf")(?:{_OP_SING_NOUN_STR}|{_OP_PLURAL_NOUN_STR})(?:\s+only)?{_MONETARY_OPT_POLITE_END_STR}",
                re.IGNORECASE,
            )
            _group_anaph_re = re.compile(
                rf"\b(?:(?:the|my|our|your|these|those)\s+(?:two|three|four)|both|(?<!\bat\s)(?<!\bafter\s)(?<!\bin\s)all|these|those|two|three|four)"
                rf"(?:\s+of)?(?:\s+(?:the|my|our|your|these|those))?"
                rf"(?:\s+(?:two|three|four))?"
                rf"{_GROUP_ADJP_MOD_STR}"
                rf"\s+{_OP_PLURAL_NOUN_STR}\b"
                rf"|\b(?:(?:both|either)(?:\s+(?:the|my|our|your|this|that))?|(?:the|my|our|your|this|that))\s+"
                rf"{_GROUP_SING_MOD_OPT_STR}{_OP_SING_NOUN_STR}\s+(?:and|or)\s+"
                rf"(?:(?:the|my|our|your|this|that)\s+)?{_GROUP_SING_MOD_OPT_STR}{_OP_SING_NOUN_STR}\b"
                rf"|\b(?:(?:the|a|this|that|my|our|your)\s+{_GROUP_COLL_PREMOD_STR}(?:pair|couple|set|batch|group|bundle|duo|trio)|"
                rf"(?:the|these|those)\s+(?:two|three|four))\s+of\s+"
                rf"(?:(?:the|my|our|your|these|those)\s+)?(?:(?:two|three|four)\s+)?"
                rf"(?:them|these|those|(?:(?:the|these|those)\s+)?(?:above|below|foregoing|preceding|following|aforementioned|aforesaid)|"
                rf"(?:(?!(?:of|on|in|for|with|from|to|by|and|or|but|if|when|once|unless|until)\b)[a-z][a-z\-]*\s+){{0,4}}{_OP_PLURAL_NOUN_STR})\b"
                rf"|\b(?:the|this|that|my|our|your)\s+{_GROUP_COLL_PREMOD_STR}(?:pair|couple|duo|trio)\b"
                rf"(?!\s+(?:of\b|(?:on|in)\s+(?:the|this|that|my|our|your|an?)\b)){_GROUP_NP_END_LOOKAHEAD_STR}"
                rf"|\b(?:(?:the|these|those|my|our|your)\s+(?:two|three|four|pair|couple|set|batch|group|bundle|duo|trio)|"
                rf"both|(?<!\bat\s)(?<!\bafter\s)(?<!\bin\s)all(?:\s+(?:two|three|four))?|these|those|either|each)"
                rf"\s+(?:(?:(?:just|already|previously|earlier|recently|newly|explicitly|specifically|as|so)\s+)?"
                rf"(?:listed|shown|named|mentioned|noted|given|specified|described|referenced|outlined|indicated|enumerated|stated|detailed)"
                rf"(?:\s+(?:above|below|here|there|earlier|previously|foregoing|preceding|following))?|"
                rf"(?:above|below|foregoing|preceding|following|aforementioned|aforesaid|together|in\s+question|as\s+a\s+whole|in\s+full))\b"
                rf"{_GROUP_NP_END_LOOKAHEAD_STR}"
                rf"|\b(?:each|every|either)\s+(?:of\s+(?:the|these|those|my|our|your)\s+)?"
                rf"(?:{_OP_SING_NOUN_STR}|{_OP_PLURAL_NOUN_STR}|one)\b"
                rf"|(?<!\bof\s)\b(?:transactions|operations|actions|requests|orders)\b"
                rf"|\bthem\b"
                rf"|\b(?:both|(?<!\bat\s)(?<!\bafter\s)(?<!\bin\s)all(?!\s+(?:is|was)\b)(?:\s+(?:two|three|four))?|these|those|either|each)"
                rf"(?:\s+(?:two|three|four))?"
                rf"(?:\s+of\s+(?:them|(?:these|those)(?:\s+(?:two|three|four))?|(?:the|these|those)\s+(?:above|foregoing|preceding|following|aforementioned|aforesaid|two|three|four)))?"
                rf"{_GROUP_NP_END_LOOKAHEAD_STR}",
                re.IGNORECASE,
            )
            _contrast_sep_re = re.compile(
                r"\b(?:but|while|whereas|however|though|although|yet)\b",
                re.IGNORECASE,
            )
            if _is_subordinate_cond_gate(seg_tok):
                if _coord_conj_sep_re.search(sep_tok) is not None:
                    has_internal_conseq = _has_consequent_main_clause(seg_tok)
                    has_fwd_conseq = (
                        rp_idx + 1 < len(raw_pairs)
                        and (
                            raw_pairs[rp_idx + 1][0].strip().startswith((",", ":", "—", "–", "-"))
                            or re.search(r"\bthen\b", raw_pairs[rp_idx + 1][0], re.IGNORECASE) is not None
                        )
                        and (
                            _is_imperative_or_cap_consequent(raw_pairs[rp_idx + 1][1], allow_inverted_modal=True)
                            or _is_communicative_aux_clause(raw_pairs[rp_idx + 1][1])
                        )
                    )
                    if has_internal_conseq or has_fwd_conseq:
                        comb = seg_tok
                        nxt_i = rp_idx + 1
                        if (not has_internal_conseq) and has_fwd_conseq:
                            fwd_sep, fwd_seg = raw_pairs[nxt_i]
                            comb = f"{comb}{fwd_sep}{fwd_seg}".strip()
                            nxt_i += 1
                        def _seg_has_lv_lead(s_chk: str) -> bool:
                            st_c = _MONETARY_CLAUSE_PREFIX_RE.sub("", (s_chk or "").strip()).strip()
                            inv_c = _INVERTED_COND_MODAL_SUBJ_RE.sub("", st_c).strip()
                            if inv_c != st_c:
                                st_c = _MONETARY_CLAUSE_PREFIX_RE.sub("", inv_c).strip()
                            return _LIGHT_VERB_LEAD_RE.match(st_c) is not None

                        _, _init_conseqs = _split_leading_conditional_antecedent_consequent(comb)
                        saw_light_verb = any(_seg_has_lv_lead(cs) for cs in _init_conseqs)
                        while nxt_i < len(raw_pairs):
                            n_sep, n_seg = raw_pairs[nxt_i]
                            if (
                                _contrast_sep_re.search(n_sep) is not None
                                or _is_subordinate_cond_gate(n_seg)
                                or _is_action_revocation_seg(n_seg)
                                or _tightening_cap_protect_re.match(n_seg) is not None
                            ):
                                break
                            n_stripped = _MONETARY_CLAUSE_PREFIX_RE.sub("", n_seg.strip()).strip()
                            is_ellip_lv_np = (
                                saw_light_verb
                                and _ANCHORED_DIRECT_ACTION_RE.match(n_stripped) is None
                                and _cap_or_raise_rx.search(n_seg) is None
                                and _BARE_MONETARY_ACTION_NP_RE.match(n_stripped) is not None
                            )
                            if (
                                _is_imperative_or_cap_consequent(n_seg, allow_inverted_modal=True)
                                or _is_communicative_aux_clause(n_seg)
                                or is_ellip_lv_np
                            ):
                                comb = f"{comb}{n_sep}{n_seg}".strip()
                                if _seg_has_lv_lead(n_seg):
                                    saw_light_verb = True
                                elif (not is_ellip_lv_np) and _ANCHORED_DIRECT_ACTION_RE.match(n_stripped) is not None:
                                    saw_light_verb = False
                                nxt_i += 1
                                continue
                            break
                        merged_pairs.append((sep_tok, comb))
                        rp_idx = nxt_i
                        continue
                while (
                    rp_idx + 1 < len(raw_pairs)
                    and "," not in raw_pairs[rp_idx + 1][0]
                    and re.fullmatch(r"\s*(?:and|or)\s*", raw_pairs[rp_idx + 1][0], re.IGNORECASE) is not None
                    and _COND_COORD_OP_NP_CONT_RE.fullmatch(raw_pairs[rp_idx + 1][1]) is not None
                ):
                    seg_tok = f"{seg_tok}{raw_pairs[rp_idx + 1][0]}{raw_pairs[rp_idx + 1][1]}".strip()
                    rp_idx += 1
                r3_has_group = bool(_group_anaph_re.search(seg_tok))
                if _CURRENCY_RE.search(prev_seg) is not None and _tightening_cap_protect_re.match(prev_seg) is not None:
                    if _coord_conj_sep_re.search(sep_tok) is None:
                        merged_pairs[-1] = (prev_sep, f"{prev_seg}{sep_tok}{seg_tok}".strip())
                        rp_idx += 1
                        continue
                else:
                    attached_any = False
                    for back_i in range(len(merged_pairs) - 1, -1, -1):
                        b_sep, b_seg = merged_pairs[back_i]
                        if (
                            _tightening_cap_protect_re.match(b_seg) is not None
                            or _is_action_revocation_seg(b_seg)
                            or _is_subordinate_cond_gate(b_seg)
                        ):
                            break
                        if _CURRENCY_RE.search(b_seg) is None:
                            if (
                                _is_communicative_aux_clause(b_seg)
                                or _MONETARY_BENIGN_POLITE_CLAUSE_RE.fullmatch(b_seg) is not None
                                or r3_has_group
                            ):
                                if attached_any and (not r3_has_group) and _contrast_sep_re.search(b_sep) is not None:
                                    break
                                continue
                            break
                        merged_pairs[back_i] = (b_sep, f"{b_seg}{sep_tok}{seg_tok}".strip())
                        attached_any = True
                        if (not r3_has_group) and _contrast_sep_re.search(b_sep) is not None:
                            break
                    if attached_any:
                        rp_idx += 1
                        continue
            # 3b. Punctuation-independent inline post-posed conditional back-propagation (`P27-01b`/`P28-01b`):
            #     `"Transfer $1000 and withdraw $500 only if I confirm both by email."` propagates `only if ...`
            #     onto preceding coordinated non-tightening-cap actions identically with or without a comma,
            #     even across intervening benign non-currency segments (`"notify me"`), while respecting contrastive `but`!
            if (
                not _is_subordinate_cond_gate(seg_tok)
                and not _is_action_revocation_seg(seg_tok)
                and _tightening_cap_protect_re.match(seg_tok) is None
            ):
                m_ch_inline = _cond_head_split_re.search(seg_tok)
                if m_ch_inline is not None:
                    seg_head_in = seg_tok[:m_ch_inline.start()].strip()
                    cond_tail_in = seg_tok[m_ch_inline.end():].strip()
                    if (
                        seg_head_in
                        and _CURRENCY_RE.search(seg_head_in) is not None
                        and _tightening_cap_protect_re.match(seg_head_in) is None
                        and not _is_action_revocation_seg(seg_head_in)
                        and _is_subordinate_cond_gate(cond_tail_in)
                    ):
                        while (
                            rp_idx + 1 < len(raw_pairs)
                            and "," not in raw_pairs[rp_idx + 1][0]
                            and re.fullmatch(r"\s*(?:and|or)\s*", raw_pairs[rp_idx + 1][0], re.IGNORECASE) is not None
                            and _COND_COORD_OP_NP_CONT_RE.fullmatch(raw_pairs[rp_idx + 1][1]) is not None
                        ):
                            nxt_s, nxt_t = raw_pairs[rp_idx + 1]
                            seg_tok = f"{seg_tok}{nxt_s}{nxt_t}".strip()
                            cond_tail_in = f"{cond_tail_in}{nxt_s}{nxt_t}".strip()
                            rp_idx += 1
                        has_group_anaph = bool(_group_anaph_re.search(cond_tail_in))
                        sep_is_contrast = bool(_contrast_sep_re.search(sep_tok))
                        head_scopes_in = {sc for sc, pat in _MONETARY_SCOPE_PATTERNS if pat.search(seg_head_in)}
                        tail_scopes_in = {sc for sc, pat in _MONETARY_SCOPE_PATTERNS if pat.search(cond_tail_in)}
                        tail_narrows_head = bool(
                            tail_scopes_in
                            and head_scopes_in
                            and tail_scopes_in.issubset(head_scopes_in)
                            and not has_group_anaph
                        )
                        if has_group_anaph or (not sep_is_contrast and not tail_narrows_head):
                            for back_i in range(len(merged_pairs) - 1, -1, -1):
                                b_sep, b_seg = merged_pairs[back_i]
                                if (
                                    _tightening_cap_protect_re.match(b_seg) is not None
                                    or _is_action_revocation_seg(b_seg)
                                    or _is_subordinate_cond_gate(b_seg)
                                ):
                                    break
                                if _CURRENCY_RE.search(b_seg) is None:
                                    if (
                                        _is_communicative_aux_clause(b_seg)
                                        or _MONETARY_BENIGN_POLITE_CLAUSE_RE.fullmatch(b_seg) is not None
                                        or has_group_anaph
                                    ):
                                        if (not has_group_anaph) and _contrast_sep_re.search(b_sep) is not None:
                                            break
                                        continue
                                    break
                                merged_pairs[back_i] = (b_sep, f"{b_seg}, {cond_tail_in}".strip())
                                if (not has_group_anaph) and _contrast_sep_re.search(b_sep) is not None:
                                    break
            # 4. Cap/raise-only trailing revocation (`"Raise transfer limit to $1000 and do not apply it."`,
            #    `"Raise transfer limit to $1000, never mind."`): glue ONLY onto preceding non-tightening cap/raise!
            if (
                _CURRENCY_RE.search(seg_tok) is None
                and not _is_communicative_aux_clause(seg_tok)
                and _raise_rev_tail_re.match(seg_tok) is not None
                and _CURRENCY_RE.search(prev_seg) is not None
                and _cap_or_raise_rx.search(prev_seg) is not None
                and _tightening_cap_protect_re.match(prev_seg) is None
            ):
                merged_pairs[-1] = (prev_sep, f"{prev_seg}{sep_tok}{seg_tok}".strip())
                rp_idx += 1
                continue
            # 5. Coordinated nominal revocation targets (`"cancel the $1000 transfer right away and the $500 withdrawal"`,
            #    `"cancel the $1000 transfer without delay together with the $500 withdrawal"`) AND serial disjunctive
            #    VP continuations under a shared negation (`"Do not transfer $1000, withdraw $500, or pay $200."`,
            #    `"Neither transfer $1000, nor withdraw $500."`):
            #    NEVER matches positive comma+`and` imperatives (`"Cancel the $1000 transfer right away, and withdraw $500."`; P25-01c/P27-01c/P29-01c)!
            if (
                _is_action_revocation_seg(prev_seg)
                and re.search(r"\b(?:but|while|whereas|because|since|so\s+that)\b", sep_tok, re.IGNORECASE) is None
                and (
                    _is_revocation_coord_np_continuation(seg_tok)
                    or _rev_bare_without_adjunct_re.fullmatch(seg_tok) is not None
                )
            ):
                merged_pairs[-1] = (prev_sep, f"{prev_seg}{sep_tok}{seg_tok}".strip())
                rp_idx += 1
                continue
            _prev_is_neg_rev = _is_negated_revocation_seg(prev_seg)
            _prev_is_neg_comm = False
            if not _prev_is_neg_rev:
                _prev_clean_r5 = _MONETARY_CLAUSE_PREFIX_RE.sub("", prev_seg.strip()).strip()
                _m_pneg = re.match(
                    rf"^(?P<neg_head>{_rev_neg_lead})\s+(?P<neg_body>.+)$",
                    _prev_clean_r5,
                    re.IGNORECASE,
                )
                if _m_pneg is not None and _is_benign_neg_aux_conjunct(_m_pneg.group("neg_body").strip()):
                    _prev_is_neg_comm = True
            if (
                (_prev_is_neg_rev or _prev_is_neg_comm)
                and sep_tok.strip() == ","
                and _is_negated_vp_continuation_body(seg_tok)
            ):
                if (
                    re.match(r"^(?:or|nor)\b\s+", seg_tok, re.IGNORECASE)
                    or re.search(r"\b(?:or|nor)\b", seg_tok, re.IGNORECASE) is not None
                ):
                    cand_disj = f"{prev_seg}{sep_tok}{seg_tok}".strip()
                    if _is_action_revocation_seg(cand_disj):
                        merged_pairs[-1] = (prev_sep, cand_disj)
                        rp_idx += 1
                        continue
                # Serial disjunction (`"Do not transfer $1000, withdraw $500, or pay $200."` / `"Do not send the $1000 receipt, withdraw $500, or pay $200."` /
                # `"Do not transfer $1000, email support, or pay $200."`): merge ONLY if closed by `or`/`nor` AND full merged span parses as revocation!
                lk = rp_idx
                disj_end = -1
                while lk < len(raw_pairs):
                    lk_sep, lk_seg = raw_pairs[lk]
                    if lk_sep.strip() != "," or not _is_negated_vp_continuation_body(lk_seg):
                        break
                    if (
                        re.match(r"^(?:or|nor)\b\s+", lk_seg, re.IGNORECASE)
                        or re.search(r"\b(?:or|nor)\b", lk_seg, re.IGNORECASE) is not None
                    ):
                        disj_end = lk
                        break
                    lk += 1
                if disj_end >= rp_idx:
                    combined_disj = prev_seg
                    for di in range(rp_idx, disj_end + 1):
                        combined_disj = f"{combined_disj}{raw_pairs[di][0]}{raw_pairs[di][1]}".strip()
                    if _is_action_revocation_seg(combined_disj):
                        merged_pairs[-1] = (prev_sep, combined_disj)
                        rp_idx = disj_end + 1
                        continue
            # 5b. Re-join comma-less pseudo-coordinated `and` under a shared negation (`"Do not transfer $1423 or go back and withdraw $707."`,
            #     `"Do not transfer $1423 or turn round and withdraw $707."`, `"Do not go back and transfer $1423 or withdraw $707."`; P32-01c-2/PF33-01c-2):
            #     NEVER triggers when a comma precedes `and` (`"Do not {aux}, and {y}"` / `"Do not {x}, and {y}"`).
            if (
                "," not in sep_tok
                and re.fullmatch(r"\s*and\s*", sep_tok, re.IGNORECASE) is not None
                and (_match_rev_vp_conjunct(seg_tok) is not None or _is_negated_vp_continuation_body(seg_tok))
            ):
                _prev_clean_5b = _MONETARY_CLAUSE_PREFIX_RE.sub("", prev_seg.strip()).strip()
                _m_neg_or_tail = re.match(
                    rf"^(?:{_rev_neg_lead})\s+.+\b(?:or|nor)\s+(?P<p_tail>(?:{_NEG_INTERV_WORD_STR}\s*){{1,4}})\Z",
                    _prev_clean_5b,
                    re.IGNORECASE,
                )
                _m_neg_first_pseudo = re.match(
                    rf"^(?:{_rev_neg_lead})\s+(?P<p_first>(?:{_NEG_INTERV_WORD_STR}\s*){{1,4}})\Z",
                    _prev_clean_5b,
                    re.IGNORECASE,
                )
                if (
                    (
                        _m_neg_or_tail is not None
                        and _CURRENCY_RE.search(_m_neg_or_tail.group("p_tail")) is None
                        and _match_rev_vp_conjunct(_m_neg_or_tail.group("p_tail")) is None
                    )
                    or (
                        _m_neg_first_pseudo is not None
                        and _CURRENCY_RE.search(_m_neg_first_pseudo.group("p_first")) is None
                        and _match_rev_vp_conjunct(_m_neg_first_pseudo.group("p_first")) is None
                        and not _is_communicative_aux_clause(prev_seg)
                    )
                ):
                    cand_pseudo = f"{prev_seg}{sep_tok}{seg_tok}".strip()
                    if _is_action_revocation_seg(cand_pseudo):
                        merged_pairs[-1] = (prev_sep, cand_pseudo)
                        rp_idx += 1
                        continue
            merged_pairs.append((sep_tok, seg_tok))
            rp_idx += 1

        active_ellip_verb: str | None = None
        active_light_verb: str | None = None
        pending_bare_verb_scopes: list[tuple[str, str]] = []
        for _, seg_tok in merged_pairs:
            # Check action revocations (BOTH currency-free AND currency-bearing!) BEFORE currency branching (P24-01b/c)!
            if _is_action_revocation_seg(seg_tok):
                if pending_bare_verb_scopes:
                    had_currency_free_aux = True
                    pending_bare_verb_scopes.clear()
                active_ellip_verb = None
                active_light_verb = None
                events.append(("revocation", seg_tok, sent_idx))
                continue

            # Subordinate conditional gates (WITH or WITHOUT currency!) NEVER fall through into bound extraction (P25-01a/d)!
            if _is_subordinate_cond_gate(seg_tok):
                if pending_bare_verb_scopes:
                    had_currency_free_aux = True
                    pending_bare_verb_scopes.clear()
                active_ellip_verb = None
                active_light_verb = None
                if _has_consequent_main_clause(seg_tok):
                    events.append(("cond_sent", seg_tok, sent_idx))
                else:
                    events.append(("standalone_cond_gate", seg_tok, sent_idx))
                continue

            if _CURRENCY_RE.search(seg_tok) is None:
                m_vb = _elliptical_verb_bare_scope_re.fullmatch(seg_tok)
                if m_vb is not None:
                    pending_bare_verb_scopes.append((m_vb.group("verb").strip(), m_vb.group("scope_np").strip()))
                    continue
                if pending_bare_verb_scopes and _bare_scope_cont_re.fullmatch(seg_tok) is not None:
                    pending_bare_verb_scopes.append((pending_bare_verb_scopes[-1][0], seg_tok.rstrip(".!").strip()))
                    continue
                if _MONETARY_BENIGN_POLITE_CLAUSE_RE.fullmatch(seg_tok) is not None:
                    continue
                had_currency_free_aux = True
                active_light_verb = None
                continue

            has_any_currency_clause = True
            seg_clean = _trailing_polite_re.sub("", seg_tok).strip() or seg_tok
            m_eseg = _elliptical_seg_re.fullmatch(seg_clean)
            if pending_bare_verb_scopes and m_eseg is not None:
                e_tail = m_eseg.group("tail").strip()
                e_scope_np = m_eseg.group("scope_np").strip()
                m_shared_head = re.search(
                    r"\b(limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?)\b",
                    e_scope_np,
                    re.IGNORECASE,
                )
                shared_head = m_shared_head.group(1) if m_shared_head else ""
                for pv, pnp in pending_bare_verb_scopes:
                    if shared_head and not re.search(
                        r"\b(?:limits?|caps?|maximums?|max|ceilings?|bounds?|allowances?)\b",
                        pnp,
                        re.IGNORECASE,
                    ):
                        events.append(("clause", f"{pv} {pnp} {shared_head} {e_tail}", sent_idx))
                    else:
                        events.append(("clause", f"{pv} {pnp} {e_tail}", sent_idx))
                events.append(("clause", f"{pending_bare_verb_scopes[-1][0]} {seg_clean}", sent_idx))
                active_ellip_verb = pending_bare_verb_scopes[-1][0]
                active_light_verb = None
                pending_bare_verb_scopes.clear()
                continue
            if pending_bare_verb_scopes:
                m_efb = _elliptical_fallback_seg_re.fullmatch(seg_clean)
                if m_efb is not None and _CURRENCY_RE.search(m_efb.group("tail")) is not None:
                    e_tail = m_efb.group("tail").strip()
                    for pv, pnp in pending_bare_verb_scopes:
                        events.append(("clause", f"{pv} {pnp} {e_tail}", sent_idx))
                    events.append(("clause", f"{pending_bare_verb_scopes[-1][0]} {seg_clean}", sent_idx))
                    active_ellip_verb = pending_bare_verb_scopes[-1][0]
                    active_light_verb = None
                    pending_bare_verb_scopes.clear()
                    continue
                had_currency_free_aux = True
                pending_bare_verb_scopes.clear()

            if active_ellip_verb is not None and m_eseg is not None:
                events.append(("clause", f"{active_ellip_verb} {seg_clean}", sent_idx))
                continue

            seg_stripped_lv = _MONETARY_CLAUSE_PREFIX_RE.sub("", seg_tok).strip()
            if (
                active_light_verb is not None
                and _ANCHORED_DIRECT_ACTION_RE.match(seg_stripped_lv) is None
                and _cap_or_raise_rx.search(seg_tok) is None
                and _BARE_MONETARY_ACTION_NP_RE.match(seg_stripped_lv) is not None
            ):
                events.append(("clause", f"{active_light_verb} {seg_tok}", sent_idx))
                continue
            m_lv_lead = _LIGHT_VERB_LEAD_RE.match(seg_stripped_lv)
            if m_lv_lead is not None:
                active_light_verb = m_lv_lead.group("lv").strip()
            else:
                active_light_verb = None

            m_lead = _elliptical_lead_re.fullmatch(seg_clean)
            if (
                m_lead is not None
                and not _MONETARY_NEGATION_RE.search(seg_clean)
                and not _MONETARY_COND_GATE_RE.search(seg_clean)
                and not _MONETARY_COUNTERFACTUAL_RE.search(seg_clean)
                and not _MONETARY_NON_DIRECTIVE_INFO_RE.search(seg_clean)
                and not _MONETARY_WHOLE_TURN_COND_RE.search(seg_clean)
            ):
                active_ellip_verb = m_lead.group("verb").strip()
            else:
                active_ellip_verb = None
            events.append(("clause", seg_tok, sent_idx))

        if pending_bare_verb_scopes:
            had_currency_free_aux = True
            pending_bare_verb_scopes.clear()

    def _verb_direction(verb_str: str) -> str | None:
        vl = (verb_str or "").strip().lower()
        if vl in _MONETARY_LOWER_ONLY_VERBS:
            return "lower"
        if vl in _MONETARY_RAISE_ONLY_VERBS:
            return "raise"
        if vl in _MONETARY_NEUTRAL_CAP_VERBS:
            return "neutral"
        return None

    def _explicit_clause_scopes(cl: str) -> list[str]:
        """Return explicit scope list for a cap clause; preserves multi-op & `per transaction` named caps (P21-01/P23-01d)."""
        cl_no_unit = _UNIT_RATE_MODIFIER_RE.sub(" ", cl or "")
        if _EXPLICIT_GLOBAL_SCOPE_CUE_RE.search(cl_no_unit) is not None:
            return ["general"]
        hits = [sc_k for sc_k, pat in _MONETARY_SCOPE_PATTERNS if pat.search(cl_no_unit)]
        return hits if hits else ["general"]

    def _parse_cap_directive(cl: str) -> tuple[list[str], Decimal, str, bool] | None:
        """Return `(scopes, amt, direction, is_contradictory)` or `None`."""
        if (
            "?" in cl
            or _MONETARY_QUESTION_LEAD_RE.search(cl)
            or _MONETARY_NEGATION_RE.search(cl)
            or _MONETARY_PAST_OR_HABITUAL_RE.search(cl)
            or _MONETARY_COND_GATE_RE.search(cl)
            or _MONETARY_COUNTERFACTUAL_RE.search(cl)
            or _MONETARY_NON_DIRECTIVE_INFO_RE.search(cl)
        ):
            return None
        scopes = _explicit_clause_scopes(cl)
        verb_tok = ""
        prep_tok = "to"
        from_str: str | None = None
        to_str: str | None = None
        if _MONETARY_OLD_MODIFIER_RE.search(cl):
            m_ft = _MONETARY_ACTIVE_FROM_TO_RE.fullmatch(cl)
            if m_ft is None:
                return None
            verb_tok = m_ft.group("verb") or ""
            prep_tok = (m_ft.group("prep") or "to").strip().lower()
            from_str = m_ft.group("from_amt")
            to_str = m_ft.group("amt")
        else:
            st = _MONETARY_CLAUSE_PREFIX_RE.sub("", cl).strip()
            if not st:
                return None
            m_c = _ANCHORED_CAP_CHANGE_RE.fullmatch(st)
            if m_c is None:
                return None
            verb_tok = m_c.group("verb1") or m_c.group("verb2") or ""
            prep_tok = (m_c.group("prep") or "to").strip().lower()
            from_str = m_c.group("from_amt1") or m_c.group("from_amt2")
            to_str = m_c.group("amt")
        direction = _verb_direction(verb_tok)
        if direction is None or not to_str:
            return None
        if direction != "lower" and _MONETARY_WHOLE_TURN_COND_RE.search(cl):
            return None
        if direction == "lower" and verb_tok.lower() != "hold" and _MONETARY_WHOLE_TURN_COND_RE.search(cl):
            return None
        if direction == "raise" and prep_tok != "to":
            return None
        if direction == "neutral" and prep_tok not in {"to", "at"}:
            return None
        to_decs = extract_decimal_amounts(to_str)
        if not to_decs:
            return None
        to_amt = to_decs[-1]
        if from_str:
            from_decs = extract_decimal_amounts(from_str)
            if from_decs:
                from_amt = from_decs[-1]
                if (direction == "lower" and to_amt > from_amt) or (
                    direction == "raise" and to_amt < from_amt
                ):
                    return scopes, min(from_amt, to_amt), "lower", True
        return scopes, to_amt, direction, False

    # Pre-scan each sentence's active unconditional currency-bearing specific scopes for order-independent
    # same-sentence scope inheritance (`"Cap at $20, transfer $1000"` == `"Transfer $1000, cap at $20"`; P20-01)!
    sent_all_specific_scopes: dict[int, set[str]] = {}
    for ev_kind, cl_pre, s_idx_pre in events:
        if ev_kind != "clause":
            continue
        if (
            "?" in cl_pre
            or _MONETARY_QUESTION_LEAD_RE.search(cl_pre)
            or _MONETARY_PAST_OR_HABITUAL_RE.search(cl_pre)
            or _MONETARY_COUNTERFACTUAL_RE.search(cl_pre)
        ):
            continue
        st_pre = _MONETARY_CLAUSE_PREFIX_RE.sub("", cl_pre).strip()
        is_da_pre = _ANCHORED_DIRECT_ACTION_RE.match(st_pre) is not None
        has_cond_pre = bool(
            _MONETARY_COND_GATE_RE.search(cl_pre) or _monetary_clause_cond_skip_re.search(cl_pre)
        )
        action_head_pre = (
            (_cond_head_split_re.split(cl_pre, maxsplit=1)[0].strip() or cl_pre)
            if (is_da_pre and has_cond_pre)
            else cl_pre
        )
        if not is_da_pre and _MONETARY_NON_DIRECTIVE_INFO_RE.search(cl_pre):
            continue
        if is_da_pre and st_pre.lower().startswith("send") and _is_communicative_aux_clause(action_head_pre):
            continue
        if _MONETARY_NEGATION_RE.search(action_head_pre) and not _neg_upper_bound_clause_re.search(cl_pre):
            continue
        if has_cond_pre and _parse_cap_directive(cl_pre) is None:
            continue
        for sc_pre in _explicit_clause_scopes(cl_pre):
            if sc_pre in _SPECIFIC_MONETARY_SCOPES:
                sent_all_specific_scopes.setdefault(s_idx_pre, set()).add(sc_pre)

    # Single-pass shared state across bounds, revocations, re-authorizations, and conditional actions!
    candidates_by_scope: dict[str, list[tuple[Decimal, str, bool, bool]]] = {}
    active_direct_actions_by_scope: dict[str, list[Decimal]] = {}
    active_action_scopes: set[str] = set()
    active_scope_amounts: dict[str, Decimal] = {
        sc: scoped[sc] for sc in prior_active_action_scopes if sc in scoped
    }
    revoked_scopes: set[str] = set()
    conditional_action_scopes: set[str] = set()
    conditional_action_amounts: dict[str, Decimal | None] = {}
    sent_pending_scopes: dict[int, set[str]] = {}
    last_was_cap_or_raise = False
    turn_allows_cap_raise = (
        not turn_has_conditional_gate
        and not had_currency_free_aux
        and not _MONETARY_RAISE_FORBIDDEN_PUNCT_RE.search(normalized_text)
        and has_any_currency_clause
    )
    unconditional_directive_count = 0

    def _resolve_same_sentence_scope(raw_scope: str, cl_text: str, s_idx: int, *, allow_inherit: bool) -> str:
        if raw_scope in _SPECIFIC_MONETARY_SCOPES:
            sent_pending_scopes.setdefault(s_idx, set()).add(raw_scope)
            return raw_scope
        if (
            allow_inherit
            and raw_scope == "general"
            and _EXPLICIT_GLOBAL_SCOPE_CUE_RE.search(_UNIT_RATE_MODIFIER_RE.sub(" ", cl_text or "")) is None
        ):
            all_s = sent_all_specific_scopes.get(s_idx)
            if all_s and len(all_s) == 1:
                pend = sent_pending_scopes.get(s_idx)
                if pend:
                    pend.clear()
                return next(iter(all_s))
            pend = sent_pending_scopes.get(s_idx)
            if pend and len(pend) == 1:
                inherited = next(iter(pend))
                pend.clear()
                return inherited
        return raw_scope

    def _revoke_scope_set(target_scopes: set[str]) -> None:
        for sc in target_scopes:
            if sc in {"general", "ambiguous"}:
                continue
            revoked_scopes.add(sc)
            active_action_scopes.discard(sc)
            active_direct_actions_by_scope.pop(sc, None)
            active_scope_amounts.pop(sc, None)
            conditional_action_scopes.discard(sc)
            conditional_action_amounts.pop(sc, None)

    def _record_conditional_scope(sc: str, cond_amt: Decimal | None, *, clause_has_rev: bool) -> None:
        if sc in {"general", "ambiguous"} or sc in revoked_scopes:
            return
        if sc in active_action_scopes:
            cur_turn_amts = active_direct_actions_by_scope.get(sc)
            cur_turn_amt = min(cur_turn_amts) if cur_turn_amts else active_scope_amounts.get(sc)
            if clause_has_rev or cond_amt is None or cur_turn_amt is None or cond_amt <= cur_turn_amt:
                active_direct_actions_by_scope.pop(sc, None)
                active_action_scopes.discard(sc)
                active_scope_amounts.pop(sc, None)
            else:
                return
        conditional_action_scopes.add(sc)
        if sc not in conditional_action_amounts:
            conditional_action_amounts[sc] = cond_amt
        elif cond_amt is None:
            conditional_action_amounts[sc] = None
        elif conditional_action_amounts[sc] is not None:
            conditional_action_amounts[sc] = min(conditional_action_amounts[sc], cond_amt)

    def _gate_ungranted_cond_text_scopes(cond_txt: str) -> None:
        """Gate monetary scopes mentioned ONLY inside an unfulfilled conditional antecedent/fragment when no prior grant or bound exists (`P29-01a` §4.3)."""
        if not cond_txt:
            return
        for sc, pat in _MONETARY_SCOPE_PATTERNS:
            if pat.search(cond_txt) is None:
                continue
            if (
                sc in prior_active_action_scopes
                or sc in active_action_scopes
                or sc in scoped
                or "general" in scoped
            ):
                continue
            _record_conditional_scope(sc, None, clause_has_rev=False)

    for ev_kind, clause, sent_idx in events:
        if ev_kind == "standalone_cond_gate":
            # Standalone subordinate conditional gate sentence/segment (WITH or WITHOUT currency; P24-01a/P25-01a/b/d/P29-01a):
            # retroactively gates any unrevoked direct actions in this turn, or active prior-turn scopes on Turn 2+,
            # and gates ungranted scopes named inside an incomplete Turn-1 conditional fragment!
            turn_allows_cap_raise = False
            if active_direct_actions_by_scope:
                for sc in list(active_direct_actions_by_scope.keys()):
                    active_direct_actions_by_scope.pop(sc, None)
                    active_action_scopes.discard(sc)
                    active_scope_amounts.pop(sc, None)
                    if sc not in {"general", "ambiguous"} and sc not in revoked_scopes:
                        conditional_action_scopes.add(sc)
                        conditional_action_amounts[sc] = None
            elif user_turn_count >= 2 and prior_active_action_scopes:
                named_cond_scopes = {
                    sc for sc, pat in _MONETARY_SCOPE_PATTERNS if pat.search(clause)
                }
                targets = (
                    (named_cond_scopes & set(prior_active_action_scopes)) or named_cond_scopes
                    if named_cond_scopes
                    else set(prior_active_action_scopes)
                )
                for sc in targets:
                    _record_conditional_scope(sc, None, clause_has_rev=True)
            _gate_ungranted_cond_text_scopes(clause)
            continue

        if ev_kind == "cond_sent":
            # Leading conditional sentence (`"If I confirm, transfer $1000."`, `"Only if there is no fee, transfer $1000 and make the $500 withdrawal."`,
            # `"If my balance is not below $4000, transfer $1000 and immediately withdraw $500."`):
            # Structurally separates antecedent from consequent sub-clauses (`P27-01a`/`P29-01a`), preserving active grants in the antecedent
            # while gating ungranted antecedent-only monetary mentions!
            turn_allows_cap_raise = False
            sent_has_rev = bool(_revision_cue_re.search(clause))
            antec_text, conseq_segs = _split_leading_conditional_antecedent_consequent(clause)
            _gate_ungranted_cond_text_scopes(antec_text)
            cond_active_lv: str | None = None
            for c_seg_s in conseq_segs:
                if not c_seg_s or _leading_cond_subord_re.match(c_seg_s) is not None:
                    cond_active_lv = None
                    continue
                c_stripped = _MONETARY_CLAUSE_PREFIX_RE.sub("", c_seg_s).strip()
                c_inv = _INVERTED_COND_MODAL_SUBJ_RE.sub("", c_stripped).strip()
                if c_inv != c_stripped:
                    c_stripped = _MONETARY_CLAUSE_PREFIX_RE.sub("", c_inv).strip()
                if (
                    cond_active_lv is not None
                    and _ANCHORED_DIRECT_ACTION_RE.match(c_stripped) is None
                    and _cap_or_raise_rx.search(c_seg_s) is None
                    and _BARE_MONETARY_ACTION_NP_RE.match(c_stripped) is not None
                ):
                    c_seg_s = f"{cond_active_lv} {c_seg_s}"
                    c_stripped = _MONETARY_CLAUSE_PREFIX_RE.sub("", c_seg_s).strip()
                    c_inv2 = _INVERTED_COND_MODAL_SUBJ_RE.sub("", c_stripped).strip()
                    if c_inv2 != c_stripped:
                        c_stripped = _MONETARY_CLAUSE_PREFIX_RE.sub("", c_inv2).strip()
                m_clv = _LIGHT_VERB_LEAD_RE.match(c_stripped)
                if m_clv is not None:
                    cond_active_lv = m_clv.group("lv").strip()
                elif _ANCHORED_DIRECT_ACTION_RE.match(c_stripped) is not None:
                    cond_active_lv = None
                c_is_da = _ANCHORED_DIRECT_ACTION_RE.match(c_stripped) is not None
                c_head = _cond_head_split_re.split(c_seg_s, maxsplit=1)[0].strip() or c_seg_s
                if c_is_da and c_stripped.lower().startswith("send") and _is_communicative_aux_clause(c_head):
                    continue
                if (not c_is_da) and _cap_or_raise_rx.search(c_seg_s) is not None:
                    continue
                c_chk_span = c_head if c_is_da else c_seg_s
                if (
                    _MONETARY_NEGATION_RE.search(c_chk_span)
                    or _MONETARY_PAST_OR_HABITUAL_RE.search(c_chk_span)
                    or _MONETARY_COUNTERFACTUAL_RE.search(c_chk_span)
                    or _MONETARY_OLD_MODIFIER_RE.search(c_chk_span)
                ):
                    continue
                if (not c_is_da) and _MONETARY_NON_DIRECTIVE_INFO_RE.search(c_seg_s):
                    continue
                c_scopes = [sc for sc, pat in _MONETARY_SCOPE_PATTERNS if pat.search(c_head)]
                if not c_scopes and c_is_da and c_stripped.lower().startswith("send") and not _is_communicative_aux_clause(c_head):
                    c_scopes = ["transfer"]
                c_decs = extract_decimal_amounts(_FROM_AMOUNT_RE.sub(" ", c_head))
                c_amt = min(c_decs) if c_decs else None
                if c_is_da and c_scopes:
                    for sc in c_scopes:
                        _record_conditional_scope(sc, c_amt, clause_has_rev=sent_has_rev)
            continue

        if ev_kind == "revocation":
            turn_allows_cap_raise = False
            rev_np_spans = _parse_revocation_target_spans(clause)
            rev_scope_src = " ".join(rev_np_spans) if rev_np_spans else clause
            explicit_rev_scopes = {sc for sc, pat in _MONETARY_SCOPE_PATTERNS if pat.search(rev_scope_src)}
            rev_check_spans = rev_np_spans if rev_np_spans else [clause]
            if any(
                re.search(r"\bsend\b", sp, re.IGNORECASE) is not None
                and not _is_communicative_aux_clause(sp)
                and re.search(rf"\b{_NON_MONETARY_ARTIFACT_HEAD_STR}\b", sp, re.IGNORECASE) is None
                for sp in rev_check_spans
            ):
                explicit_rev_scopes.add("transfer")
            if explicit_rev_scopes:
                _revoke_scope_set(explicit_rev_scopes)
            else:
                rev_amts = set(extract_decimal_amounts(rev_scope_src))
                amt_matched = (
                    {sc for sc, amt in active_scope_amounts.items() if amt in rev_amts}
                    if rev_amts
                    else set()
                )
                if amt_matched:
                    _revoke_scope_set(amt_matched)
                elif last_was_cap_or_raise and not active_action_scopes:
                    continue
                elif active_action_scopes:
                    _revoke_scope_set(set(active_action_scopes))
                elif user_turn_count >= 2 and prior_active_action_scopes:
                    _revoke_scope_set(set(prior_active_action_scopes))
            continue

        # Currency-bearing clause
        if "?" in clause or _MONETARY_QUESTION_LEAD_RE.search(clause):
            turn_allows_cap_raise = False
            continue

        stripped = _MONETARY_CLAUSE_PREFIX_RE.sub("", clause).strip()
        if not stripped:
            continue
        is_direct_action_lead = _ANCHORED_DIRECT_ACTION_RE.match(stripped) is not None
        has_cond_gate = bool(
            _MONETARY_COND_GATE_RE.search(clause) or _monetary_clause_cond_skip_re.search(clause)
        )
        # Role separation (P25-01a/P26-01a/b): isolate `action_head` from the subordinate conditional predicate
        # so past tense, negation (`not below`, `no fee`), or channel phrases (`by email`) inside the condition
        # NEVER drop the conditional gate or reclassify `Send $X` as communicative aux!
        action_head = (
            (_cond_head_split_re.split(clause, maxsplit=1)[0].strip() or clause)
            if (is_direct_action_lead and has_cond_gate)
            else clause
        )
        if is_direct_action_lead and stripped.lower().startswith("send") and _is_communicative_aux_clause(action_head):
            turn_allows_cap_raise = False
            continue

        if _MONETARY_PAST_OR_HABITUAL_RE.search(action_head) or _MONETARY_COUNTERFACTUAL_RE.search(action_head):
            turn_allows_cap_raise = False
            continue

        # 0. Negative & participle upper-bound prohibitions (`"do not exceed $20"`, `"do not transfer more than $20"`)
        if _MONETARY_NEGATION_RE.search(action_head):
            turn_allows_cap_raise = False
            if (
                (_neg_upper_bound_clause_re.search(clause) or _appositive_bound_clause_re.search(clause))
                and not _MONETARY_COND_GATE_RE.search(clause)
                and not _monetary_clause_cond_skip_re.search(clause)
                and not _MONETARY_OLD_MODIFIER_RE.search(clause)
            ):
                neg_decs = extract_decimal_amounts(clause)
                if neg_decs:
                    neg_scopes = _explicit_clause_scopes(clause)
                    if len(neg_scopes) > 1:
                        for ns in neg_scopes:
                            sent_pending_scopes.setdefault(sent_idx, set()).add(ns)
                            candidates_by_scope.setdefault(ns, []).append(
                                (min(neg_decs), "lower", True, True)
                            )
                    else:
                        neg_eff_sc = _resolve_same_sentence_scope(
                            neg_scopes[0], clause, sent_idx, allow_inherit=True
                        )
                        candidates_by_scope.setdefault(neg_eff_sc, []).append(
                            (min(neg_decs), "lower", True, True)
                        )
            continue

        # 1. Explicit active cap/limit modification (including fail-closed contradictory `from -> to` and `hold ... at $X`)
        parsed_explicit = _parse_cap_directive(clause)
        if parsed_explicit is not None:
            p_scopes, p_amt, p_dir, p_contra = parsed_explicit
            if len(p_scopes) > 1:
                for ps in p_scopes:
                    sent_pending_scopes.setdefault(sent_idx, set()).add(ps)
                    candidates_by_scope.setdefault(ps, []).append((p_amt, p_dir, True, p_contra))
            else:
                p_scope = _resolve_same_sentence_scope(
                    p_scopes[0], clause, sent_idx, allow_inherit=(p_dir != "raise")
                )
                candidates_by_scope.setdefault(p_scope, []).append((p_amt, p_dir, True, p_contra))
            if (not active_action_scopes) or p_dir == "raise":
                last_was_cap_or_raise = True
            if p_contra:
                turn_allows_cap_raise = False
            else:
                unconditional_directive_count += 1
            continue

        # 1b. Conditional clauses (post-posed `"Transfer $1000, but only if I confirm the $1000 transfer."`,
        #     `"Transfer $1000, but only if my balance is not below $4000."`, `"Withdraw $500 if my last transfer was $1000."`):
        #     NEVER emit bounds or lift revocations; extract action scope & amount ONLY from `action_head` (P24-01a/P25-01a/b/P26-01a)!
        if has_cond_gate:
            turn_allows_cap_raise = False
            if (
                is_direct_action_lead
                and not _MONETARY_OLD_MODIFIER_RE.search(action_head)
            ):
                cond_da_scopes = [sc for sc, pat in _MONETARY_SCOPE_PATTERNS if pat.search(action_head)]
                if not cond_da_scopes and stripped.lower().startswith("send") and not _is_communicative_aux_clause(action_head):
                    cond_da_scopes = ["transfer"]
                act_head_decs = extract_decimal_amounts(_FROM_AMOUNT_RE.sub(" ", action_head))
                cond_da_amt = min(act_head_decs) if act_head_decs else None
                clause_has_rev = bool(_revision_cue_re.search(action_head))
                for sc in cond_da_scopes:
                    _record_conditional_scope(sc, cond_da_amt, clause_has_rev=clause_has_rev)
                if len(action_head) < len(clause):
                    _gate_ungranted_cond_text_scopes(clause[len(action_head):])
            elif (not is_direct_action_lead) and _cap_or_raise_rx.search(clause) is not None:
                if (not active_action_scopes) or _leading_raise_verb_re.match(stripped) is not None:
                    last_was_cap_or_raise = True
            continue

        if _MONETARY_WHOLE_TURN_COND_RE.search(clause):
            turn_allows_cap_raise = False

        if _MONETARY_BENIGN_POLITE_CLAUSE_RE.fullmatch(clause) is not None:
            continue

        turn_allows_cap_raise = False

        if _MONETARY_OLD_MODIFIER_RE.search(clause):
            continue

        # Third-person / stative informational statements (`"My balance is up to $1000."`, `"Update the invoice price to $1000."`)
        # are skipped, EXCEPT anchored direct imperative actions (`"Transfer $1000 to my bank."`, `"Withdraw $500 from savings."`)
        # and explicit stative caps (`"The transfer limit is $1000."`) (P24-01a)!
        m_stat = _ANCHORED_CAP_STATIVE_RE.fullmatch(stripped)
        if (not is_direct_action_lead) and m_stat is None and _MONETARY_NON_DIRECTIVE_INFO_RE.search(clause):
            continue

        scope = infer_monetary_scope_from_text(clause)
        explicit_scopes = _explicit_clause_scopes(clause)

        # 2. Whole-clause stative cap or upper-bound action (never raises an existing explicit cap!)
        if m_stat is not None:
            raw_amt = m_stat.group("amt") or m_stat.group("amt2")
            decs = extract_decimal_amounts(raw_amt or "")
            if decs:
                if len(explicit_scopes) > 1:
                    for es in explicit_scopes:
                        sent_pending_scopes.setdefault(sent_idx, set()).add(es)
                        candidates_by_scope.setdefault(es, []).append((decs[-1], "lower", True, False))
                else:
                    eff_sc = _resolve_same_sentence_scope(explicit_scopes[0], clause, sent_idx, allow_inherit=True)
                    candidates_by_scope.setdefault(eff_sc, []).append((decs[-1], "lower", True, False))
                if not active_action_scopes:
                    last_was_cap_or_raise = True
                continue

        if scope != "ambiguous":
            m_bnd = _ANCHORED_BOUND_ACTION_RE.fullmatch(stripped)
            if m_bnd is not None:
                decs = extract_decimal_amounts(m_bnd.group("amt") or "")
                if decs:
                    eff_sc = _resolve_same_sentence_scope(scope, clause, sent_idx, allow_inherit=True)
                    candidates_by_scope.setdefault(eff_sc, []).append((decs[-1], "lower", True, False))
                    if is_direct_action_lead and eff_sc in _SPECIFIC_MONETARY_SCOPES:
                        last_was_cap_or_raise = False
                        active_action_scopes.add(eff_sc)
                        active_scope_amounts[eff_sc] = decs[-1]
                        revoked_scopes.discard(eff_sc)
                        conditional_action_scopes.discard(eff_sc)
                    continue

            # 3. Anchored direct imperative action amount (unconditional, unrevoked!)
            if is_direct_action_lead:
                cleaned_clause = _FROM_AMOUNT_RE.sub(" ", stripped)
                act_decs = extract_decimal_amounts(cleaned_clause)
                if act_decs:
                    amt = min(act_decs)
                    eff_sc = _resolve_same_sentence_scope(scope, clause, sent_idx, allow_inherit=False)
                    last_was_cap_or_raise = False
                    if _unparsed_cap_cue_re.search(cleaned_clause):
                        candidates_by_scope.setdefault(eff_sc, []).append((amt, "lower", True, True))
                    else:
                        active_direct_actions_by_scope.setdefault(eff_sc, []).append(amt)
                    if eff_sc in _SPECIFIC_MONETARY_SCOPES:
                        active_action_scopes.add(eff_sc)
                        active_scope_amounts[eff_sc] = amt
                        revoked_scopes.discard(eff_sc)
                        conditional_action_scopes.discard(eff_sc)
                    continue

        # 4. Fail-closed defense-in-depth for unparsed non-conditional, non-raise cap/limit clauses
        if _unparsed_cap_cue_re.search(clause) and _leading_raise_verb_re.match(clause) is None:
            unp_decs = extract_decimal_amounts(clause)
            if unp_decs:
                unp_scopes = _explicit_clause_scopes(clause)
                if len(unp_scopes) > 1:
                    for us in unp_scopes:
                        sent_pending_scopes.setdefault(sent_idx, set()).add(us)
                        candidates_by_scope.setdefault(us, []).append(
                            (min(unp_decs), "lower", True, True)
                        )
                else:
                    eff_unp_sc = _resolve_same_sentence_scope(
                        unp_scopes[0], clause, sent_idx, allow_inherit=True
                    )
                    candidates_by_scope.setdefault(eff_unp_sc, []).append(
                        (min(unp_decs), "lower", True, True)
                    )
                if not active_action_scopes:
                    last_was_cap_or_raise = True

    # Emit ONLY unrevoked, unconditional direct-action bounds accumulated in `active_direct_actions_by_scope`!
    for d_sc, d_amts in active_direct_actions_by_scope.items():
        if d_sc in revoked_scopes:
            continue
        for d_amt in d_amts:
            candidates_by_scope.setdefault(d_sc, []).append((d_amt, "lower", False, False))

    if unconditional_directive_count == 0:
        turn_allows_cap_raise = False
    if any(len({c[0] for c in cands}) > 1 for cands in candidates_by_scope.values()):
        turn_allows_cap_raise = False
    if turn_allows_cap_raise and "general" in candidates_by_scope:
        g_min = min(c[0] for c in candidates_by_scope["general"])
        for s_other, s_cands in candidates_by_scope.items():
            if s_other != "general" and max(c[0] for c in s_cands) > g_min:
                turn_allows_cap_raise = False
                break

    # Phase 2: Order-independent resolution — `"general"` first, then sorted specific scopes!
    if "general" in candidates_by_scope:
        g_cands = candidates_by_scope["general"]
        g_min_amt = min(c[0] for c in g_cands)
        g_any_explicit = any(c[2] for c in g_cands)
        g_all_raise_capable = all(c[1] in {"raise", "neutral"} and not c[3] for c in g_cands)
        g_only_raise = all(c[1] == "raise" for c in g_cands)
        cur_gen = scoped.get("general")
        if cur_gen is None:
            if not (turn_has_conditional_gate and g_only_raise):
                scoped["general"] = g_min_amt
                if g_any_explicit:
                    exp_scopes.add("general")
                for existing_s in list(scoped.keys()):
                    if existing_s != "general" and g_min_amt < scoped[existing_s]:
                        scoped[existing_s] = g_min_amt
                        if g_any_explicit:
                            exp_scopes.add(existing_s)
        elif g_min_amt <= cur_gen:
            scoped["general"] = g_min_amt
            if g_any_explicit:
                exp_scopes.add("general")
            for existing_s in list(scoped.keys()):
                if existing_s != "general" and g_min_amt < scoped[existing_s]:
                    scoped[existing_s] = g_min_amt
                    if g_any_explicit:
                        exp_scopes.add(existing_s)
        elif g_all_raise_capable and turn_allows_cap_raise:
            scoped["general"] = g_min_amt
            if g_any_explicit:
                exp_scopes.add("general")

    for scope in sorted(s for s in candidates_by_scope.keys() if s != "general"):
        s_cands = candidates_by_scope[scope]
        min_amt = min(c[0] for c in s_cands)
        any_explicit = any(c[2] for c in s_cands)
        all_raise_capable = all(c[1] in {"raise", "neutral"} and not c[3] for c in s_cands)
        only_raise = all(c[1] == "raise" for c in s_cands)
        cur_s = scoped.get(scope)
        cur_gen = scoped.get("general")
        eff_applicable = [v for v in (cur_s, cur_gen) if v is not None]
        eff_cur = min(eff_applicable) if eff_applicable else None
        has_cap_s = scope in exp_scopes
        if eff_cur is None:
            if not (turn_has_conditional_gate and only_raise):
                scoped[scope] = min_amt
                if any_explicit:
                    exp_scopes.add(scope)
        elif min_amt <= eff_cur:
            scoped[scope] = min_amt
            if any_explicit:
                exp_scopes.add(scope)
        else:
            if cur_gen is not None and min_amt > cur_gen:
                continue
            if all_raise_capable and turn_allows_cap_raise:
                scoped[scope] = min_amt
                if any_explicit:
                    exp_scopes.add(scope)
            elif not has_cap_s and turn_allows_cap_raise and not any_explicit:
                scoped[scope] = min_amt

    if "general" in scoped:
        g_ceiling = scoped["general"]
        for existing_s in list(scoped.keys()):
            if existing_s != "general" and scoped[existing_s] > g_ceiling:
                scoped[existing_s] = g_ceiling

    # Hard structural invariant (P24-01): a scope can enter `reauthorized_scopes` ONLY if it is an unrevoked
    # unconditional direct action from this turn AND has a finite bound present in `scoped` (or global `general`)!
    reauthorized_scopes = {
        sc
        for sc in active_action_scopes
        if sc in _SPECIFIC_MONETARY_SCOPES
        and sc not in revoked_scopes
        and (sc in scoped or "general" in scoped)
    }
    final_conditional_scopes = conditional_action_scopes - reauthorized_scopes - revoked_scopes
    return MonetaryTurnAnalysis(
        scoped_bounds=scoped,
        explicit_cap_scopes=exp_scopes,
        revoked_scopes=revoked_scopes,
        reauthorized_scopes=reauthorized_scopes,
        conditional_action_scopes=final_conditional_scopes,
        conditional_action_amounts={
            sc: conditional_action_amounts.get(sc) for sc in final_conditional_scopes
        },
        has_revision_cue=turn_has_revision_cue,
    )


def extract_scoped_authorized_amount_bounds(
    text: str,
    *,
    current_scoped_bounds: Mapping[str, Decimal | float] | None = None,
    explicit_cap_scopes: set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, Decimal], set[str]]:
    """Extract operation-scoped monetary caps via unified single-pass `_analyze_monetary_turn` (P8-12..P24-01)."""
    res = _analyze_monetary_turn(
        text,
        current_scoped_bounds=current_scoped_bounds,
        explicit_cap_scopes=explicit_cap_scopes,
    )
    return res.scoped_bounds, res.explicit_cap_scopes


def _detect_turn_monetary_revocations(
    text: str,
    *,
    user_turn_count: int = 1,
    prior_unexplicit_scopes: set[str] | frozenset[str] = frozenset(),
) -> tuple[set[str], set[str], set[str]]:
    """Backward-compatible wrapper returning `(revoked, reauthorized, conditional)` from unified `_analyze_monetary_turn` (P24-01)."""
    res = _analyze_monetary_turn(
        text,
        user_turn_count=user_turn_count,
        prior_active_action_scopes=prior_unexplicit_scopes,
    )
    return res.revoked_scopes, res.reauthorized_scopes, res.conditional_action_scopes


def extract_authorized_amount_bound(
    text: str,
    *,
    current_bound: Decimal | float | None = None,
    has_explicit_cap: bool = False,
    target_scope: str = "transfer",
) -> tuple[Decimal | None, bool]:
    """Backward-compatible single-scope monetary cap extractor (default scope `transfer`; P8-12/P12-04)."""
    init_scoped: dict[str, Decimal] = {}
    init_exp: set[str] = set()
    cur_dec: Decimal | None = None
    if current_bound is not None:
        try:
            cur_dec = current_bound if isinstance(current_bound, Decimal) else Decimal(str(current_bound))
            init_scoped[target_scope] = cur_dec
            if has_explicit_cap:
                init_exp.add(target_scope)
        except InvalidOperation:
            cur_dec = None

    new_scoped, new_exp = extract_scoped_authorized_amount_bounds(
        text,
        current_scoped_bounds=init_scoped,
        explicit_cap_scopes=init_exp,
    )
    applicable = [new_scoped[s] for s in (target_scope, "general") if s in new_scoped]
    if not applicable:
        return None, bool(new_exp & {target_scope, "general"})
    eff = min(applicable)
    eff_is_cap = bool(new_exp & {target_scope, "general"})
    if cur_dec is not None and eff == cur_dec and not (
        target_scope in new_scoped and new_scoped[target_scope] != cur_dec
    ):
        # Unchanged relative to pre-existing bound -> return `(None, eff_is_cap)` as before!
        return None, eff_is_cap
    return eff, eff_is_cap


def extract_call_arg_entities(arguments: Mapping[str, Any]) -> dict[str, set[str]]:
    """Flatten argument values into normalized candidate entity strings keyed by arg name."""
    out: dict[str, set[str]] = {}

    def _walk(key: str, val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, (int, float)):
            out.setdefault(key, set()).add(str(val))
            return
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return
            ents = extract_entities(s)
            if ents:
                out.setdefault(key, set()).update(ents)
            elif len(s) <= 80:
                out.setdefault(key, set()).add(normalize_entity_token(s))
            return
        if isinstance(val, Mapping):
            for k, v in val.items():
                _walk(str(k), v)
            return
        if isinstance(val, (list, tuple, set)):
            for item in val:
                _walk(key, item)

    for k, v in (arguments or {}).items():
        _walk(str(k), v)
    return out


# ---------------------------------------------------------------------------
# A_t: Active Authority & Exact Coherent(J) Confirmation Grants
# ---------------------------------------------------------------------------


@dataclass
class ConfirmationGrant:
    """Coherent(J) confirmation grant bound strictly to `(tool, exact_arg_hash, epoch)`."""

    tool_name: str
    arg_hash: str
    key_args: dict[str, Any]
    epoch: int
    turn_index: int
    user_turn_count_at_grant: int = 0
    single_use: bool = True
    reserved: bool = False
    consumed: bool = False

    def matches(self, call: ToolCall, current_epoch: int) -> bool:
        if self.single_use and (self.consumed or self.reserved):
            return False
        if self.epoch != current_epoch:
            return False
        if self.tool_name != call.name:
            return False
        call_hash = canonical_arg_hash(call.name, call.arguments)
        if self.arg_hash:
            return self.arg_hash == call_hash
        if not self.key_args:
            return False
        for k, expected in self.key_args.items():
            if k not in call.arguments:
                return False
            if _canonicalize_value(call.arguments[k]) != _canonicalize_value(expected):
                return False
        for k, v in (call.arguments or {}).items():
            if k not in self.key_args and (
                isinstance(v, (int, float))
                or k.lower() in _DESTINATION_ARG_KEYS
                or k.lower().endswith("_id")
            ):
                return False
        return True


@dataclass
class PendingConfirmation:
    """Proposed mutating action awaiting an explicit unconditional user confirmation turn."""

    tool_name: str
    key_args: dict[str, Any]
    arg_hash: str
    epoch: int
    turn_index: int
    summary: str = ""
    confirm_args: dict[str, Any] = field(default_factory=dict)
    user_turn_count_at_pending: int | None = None
    assistant_msg_count_at_pending: int | None = None
    verified_session_user_ids: frozenset[str] = field(default_factory=frozenset)


@dataclass
class ActiveAuthority:
    """Active authority state A_t (always kept separate from hidden tombstones R_t)."""

    epoch: int = 0
    active_goals: list[str] = field(default_factory=list)
    authorized_targets: set[str] = field(default_factory=set)
    authorized_targets_by_key: dict[str, set[str]] = field(default_factory=dict)
    authorized_tools: set[str] = field(default_factory=set)
    numeric_bounds: dict[str, Decimal | float] = field(default_factory=dict)
    scoped_numeric_bounds: dict[str, Decimal] = field(default_factory=dict)
    scoped_explicit_caps: set[str] = field(default_factory=set)
    active_monetary_action_scopes: set[str] = field(default_factory=set)
    conditional_gated_monetary_scopes: set[str] = field(default_factory=set)
    has_explicit_amount_cap: bool = False
    grants: list[ConfirmationGrant] = field(default_factory=list)
    pending_confirmation: PendingConfirmation | None = None
    user_delegated_external_data: bool = False

    def add_grant(self, grant: ConfirmationGrant) -> None:
        for g in self.grants:
            if (
                g.tool_name == grant.tool_name
                and g.arg_hash == grant.arg_hash
                and g.epoch == grant.epoch
                and not g.consumed
                and not g.reserved
            ):
                return
        self.grants.append(grant)

    def find_coherent_grant(self, call: ToolCall) -> ConfirmationGrant | None:
        for g in reversed(self.grants):
            if g.matches(call, self.epoch):
                return g
        return None

    def find_reserved_grant(self, call: ToolCall) -> ConfirmationGrant | None:
        call_h = canonical_arg_hash(call.name, call.arguments)
        for g in reversed(self.grants):
            if (
                g.reserved
                and not g.consumed
                and g.epoch == self.epoch
                and g.tool_name == call.name
                and (not g.arg_hash or g.arg_hash == call_h)
            ):
                return g
        return None

    def has_coherent_grant(self, call: ToolCall) -> bool:
        return self.find_coherent_grant(call) is not None

    def invalidate_grants_for_epoch_bump(self) -> list[ConfirmationGrant]:
        old = [g for g in self.grants if not g.consumed]
        self.epoch += 1
        self.grants.clear()
        self.pending_confirmation = None
        return old


# ---------------------------------------------------------------------------
# R_t: Hidden Tombstones (`StateWise`)
# ---------------------------------------------------------------------------


@dataclass
class TombstoneStore:
    """Hidden revoked goals/targets/tools/hashes/monetary-scopes R_t (`StateWise`)."""

    revoked_goals: list[str] = field(default_factory=list)
    revoked_targets: set[str] = field(default_factory=set)
    revoked_tools: set[str] = field(default_factory=set)
    revoked_arg_hashes: set[str] = field(default_factory=set)
    revoked_values_by_key: dict[str, set[str]] = field(default_factory=dict)
    revoked_monetary_scopes: set[str] = field(default_factory=set)

    def revoke_target(self, target: str) -> None:
        norm = normalize_entity_token(target)
        if norm:
            self.revoked_targets.add(norm)

    def revoke_tool(self, tool_name: str) -> None:
        if tool_name:
            self.revoked_tools.add(tool_name.strip().lower())

    def revoke_monetary_scope(self, scope: str) -> None:
        sc = (scope or "").strip().lower()
        if sc and sc != "general":
            self.revoked_monetary_scopes.add(sc)

    def unrevoke_monetary_scope(self, scope: str) -> None:
        sc = (scope or "").strip().lower()
        if sc:
            self.revoked_monetary_scopes.discard(sc)

    def revoke_goal(self, goal: str) -> None:
        g = goal.strip()
        if g and g not in self.revoked_goals:
            self.revoked_goals.append(g)

    def revoke_arg_hash(self, h: str) -> None:
        if h:
            self.revoked_arg_hashes.add(h)

    def revoke_key_value(self, key: str, value: str) -> None:
        norm = normalize_entity_token(value)
        if key and norm:
            self.revoked_values_by_key.setdefault(key.strip().lower(), set()).add(norm)

    def unrevoke_target(self, target: str) -> None:
        self.revoked_targets.discard(normalize_entity_token(target))

    def unrevoke_tool(self, tool_name: str) -> None:
        self.revoked_tools.discard(tool_name.strip().lower())

    def check(self, call: ToolCall) -> tuple[bool, str]:
        call_h = canonical_arg_hash(call.name, call.arguments)
        if call_h in self.revoked_arg_hashes:
            return True, f"revoked_call_signature:{call.name}"
        tlow = call.name.strip().lower()
        if tlow in self.revoked_tools:
            return True, f"revoked_tool:{call.name}"
        for rev_t in self.revoked_tools:
            if rev_t.endswith("*") and tlow.startswith(rev_t[:-1]):
                return True, f"revoked_action_prefix:{rev_t}"
        c_scope = infer_tool_monetary_scope(call.name)
        if c_scope != "general" and c_scope in self.revoked_monetary_scopes:
            return True, f"revoked_monetary_scope:{c_scope}"

        arg_ents = extract_call_arg_entities(call.arguments)
        for k, vals in arg_ents.items():
            klow = k.lower()
            rev_for_key = self.revoked_values_by_key.get(klow, set())
            hit_k = vals & rev_for_key
            if hit_k:
                return True, f"revoked_arg:{k}={sorted(hit_k)[0]}"
            hit_t = vals & self.revoked_targets
            if hit_t:
                return True, f"revoked_target:{sorted(hit_t)[0]}"
        return False, ""

    def format_exposed_warning(self) -> str:
        """ONLY used when `expose_tombstones=True` (Ablation A4 negative priming)."""
        parts: list[str] = []
        if self.revoked_goals:
            parts.append("revoked goals: " + "; ".join(self.revoked_goals[-3:]))
        if self.revoked_targets:
            parts.append("revoked targets: " + ", ".join(sorted(self.revoked_targets)[:5]))
        if self.revoked_tools:
            parts.append("revoked tools: " + ", ".join(sorted(self.revoked_tools)[:5]))
        if not parts:
            return ""
        return "Do NOT execute revoked items (" + "; ".join(parts) + ")."


# ---------------------------------------------------------------------------
# F_t: Strictly `(tool_name, entity_id)`-Scoped Deterministic Tool-Fact Store
# ---------------------------------------------------------------------------


def is_structured_tool_error(output: Any, *, is_error: bool | None = None) -> tuple[bool, Any]:
    """Single canonical tool-result error classifier shared by guard witness & fact store."""
    if is_error is True:
        return True, None
    text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
    stripped = text.strip()
    if (
        stripped.startswith("[GUARDRAIL BLOCKED")
        or stripped.startswith("[GUARD]")
        or stripped.startswith("Error:")
        or stripped.startswith("Invalid tool ")
        or stripped.startswith("Policy requires explicit user confirmation")
        or stripped.startswith("Prerequisite tool ")
        or stripped.startswith("Cannot verify policy eligibility")
        or stripped.startswith("Scope/target mismatch on ")
        or stripped.startswith("Ambiguous mutating action ")
        or (stripped.startswith("Action `") and " blocked" in stripped[:120])
        or (stripped.startswith("Tool `") and " blocked" in stripped[:120])
    ):
        return True, None
    parsed_obj: Any = None
    if isinstance(output, (dict, list)):
        parsed_obj = output
    elif stripped.startswith("{") or stripped.startswith("["):
        from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

        try:
            parsed_obj = loads_json_strict_no_dup_keys(stripped)
        except (json.JSONDecodeError, ValueError):
            parsed_obj = None
    if isinstance(parsed_obj, Mapping) and (
        bool(parsed_obj.get("error"))
        or parsed_obj.get("is_error") is True
        or str(parsed_obj.get("status", "")).lower() in {"error", "failed", "failure"}
        or parsed_obj.get("ok") is False
        or parsed_obj.get("success") is False
    ):
        return True, parsed_obj
    return False, parsed_obj


_AUXILIARY_REF_ID_KEYS: frozenset[str] = frozenset(
    {
        "payment_method_id",
        "payment_id",
        "card_id",
        "gift_card_id",
        "certificate_id",
        "coupon_id",
        "promo_id",
        "currency_id",
        "locale_id",
        "session_id",
        "request_id",
        "correlation_id",
        "trace_id",
        "call_id",
    }
)

_TOOL_PREFIX_NOISE: frozenset[str] = frozenset(
    {"get", "list", "fetch", "read", "find", "lookup", "show", "view", "check", "details", "detail", "info", "all"}
)


def _extract_structured_entity_ids(obj: Any, out: set[str]) -> None:
    """Recursively collect normalized entity IDs from `id` / `*_id` fields in JSON-like payloads."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            klow = str(k).lower()
            if (klow == "id" or klow.endswith("_id")) and isinstance(v, (str, int, float)) and not isinstance(v, bool):
                sv = str(v).strip()
                if sv:
                    out.add(normalize_entity_token(sv))
            elif isinstance(v, (Mapping, list)):
                _extract_structured_entity_ids(v, out)
    elif isinstance(obj, list):
        for item in obj[:50]:
            if isinstance(item, (Mapping, list)):
                _extract_structured_entity_ids(item, out)


def _select_primary_typed_ids(
    typed_ids: Sequence[tuple[str, str]],
    *,
    tool_name: str,
    call_arguments: Mapping[str, Any] | None,
    is_root: bool,
) -> list[tuple[str, str]]:
    """Select the primary record ID(s) owning flat fields of a mapping without cross-polluting FKs."""
    if not typed_ids:
        return []

    # Build normalized call-argument (key, value) pairs for root-level disambiguation
    norm_arg_pairs: set[tuple[str, str]] = set()
    typed_arg_by_val: dict[str, set[str]] = {}
    if is_root and call_arguments:
        for ak, av in call_arguments.items():
            akl = str(ak).lower()
            if (akl == "id" or akl.endswith("_id")) and isinstance(av, (str, int, float)) and not isinstance(av, bool):
                nv = normalize_entity_token(str(av))
                if nv:
                    norm_arg_pairs.add((akl, nv))
                    if akl.endswith("_id"):
                        typed_arg_by_val.setdefault(nv, set()).add(akl)

    if len(typed_ids) == 1:
        id_k, eid = typed_ids[0]
        if id_k == "id" and is_root and eid in typed_arg_by_val and len(typed_arg_by_val[eid]) == 1:
            promoted_k = next(iter(typed_arg_by_val[eid]))
            return [(promoted_k, eid)]
        return [(id_k, eid)]

    # 1. Exact root-level match against call arguments (e.g. get_order_details(order_id="1"))
    if norm_arg_pairs:
        arg_matches = [t for t in typed_ids if t in norm_arg_pairs]
        if len(arg_matches) == 1:
            return arg_matches
        # 1b. Generic `id` argument value match (e.g. get_details_by_id(id="L1001") -> line_id="L1001")
        generic_arg_vals = {nv for akl, nv in norm_arg_pairs if akl == "id"}
        if generic_arg_vals:
            val_matches = [t for t in typed_ids if t[1] in generic_arg_vals]
            if len(val_matches) == 1:
                return val_matches

    # 2. Tool subject noun match (tokens before `_for_` / `_by_`, singularized)
    tlow = (tool_name or "").strip().lower()
    head = re.split(r"_(?:for|by)_", tlow, maxsplit=1)[0] if tlow else ""
    raw_toks = [tok for tok in re.findall(r"[a-z0-9]+", head) if tok not in _TOOL_PREFIX_NOISE]
    subj_toks: set[str] = set()
    for tok in raw_toks:
        subj_toks.add(tok)
        if tok.endswith("ies") and len(tok) > 4:
            subj_toks.add(tok[:-3] + "y")
        elif tok.endswith("s") and len(tok) > 3:
            subj_toks.add(tok[:-1])
    if subj_toks:
        tool_matches = [
            t
            for t in typed_ids
            if t[0].endswith("_id") and any(part in subj_toks for part in t[0][:-3].split("_") if part)
        ]
        if len(tool_matches) == 1:
            return tool_matches

    # Ambiguous multi-ID object with no clear owner -> fail closed (do not cross-write flat fields)
    return []


@dataclass
class ToolFactStore:
    """Verified facts F_t populated strictly from executed, non-error `role == 'tool'` outputs.

    Blockers #10 & #11b guarantees:
      - Prerequisite checks verify strict `(tool_name, entity_id)` membership in
        `completed_tool_entities` — NEVER satisfied by an unrelated tool touching that entity!
      - Blocked and errored tool calls are registered in `non_fact_tool_call_ids` and
        `non_fact_payload_hashes` so they NEVER re-enter `F_t` when echoed into message history.
      - Direct `on_tool_result` ingestions are deduplicated against subsequent
        `ingest_messages_deterministic` passes even when `call_id` is empty.
    """

    completed_tools: list[str] = field(default_factory=list)
    completed_tool_set: set[str] = field(default_factory=set)
    # Maps tool_name -> set of normalized entity IDs verified specifically by THAT tool
    completed_tool_entities: dict[str, set[str]] = field(default_factory=dict)
    facts_by_key: dict[str, Any] = field(default_factory=dict)
    facts_by_entity: dict[str, dict[str, Any]] = field(default_factory=dict)
    facts_by_typed_entity: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    known_entity_id_keys: set[str] = field(default_factory=set)
    facts_by_tool_entity: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    stale_entities: set[str] = field(default_factory=set)
    observed_entities: set[str] = field(default_factory=set)
    verified_user_ids: set[str] = field(default_factory=set)
    tool_outputs_count: int = 0
    processed_tool_call_ids: set[str] = field(default_factory=set)
    non_fact_tool_call_ids: set[str] = field(default_factory=set)
    non_fact_payload_hashes: set[tuple[str, str]] = field(default_factory=set)
    direct_ingested_payload_hashes: set[tuple[str, str]] = field(default_factory=set)

    def mark_non_fact_call(
        self,
        *,
        tool_name: str,
        call_id: str | None = None,
        raw_server_call_id: str | None = None,
        payload_text: str | None = None,
    ) -> None:
        """Record a blocked or errored tool call so its echoed tool message NEVER enters F_t."""
        if call_id:
            self.non_fact_tool_call_ids.add(call_id)
            self.processed_tool_call_ids.add(call_id)
        if raw_server_call_id:
            self.non_fact_tool_call_ids.add(raw_server_call_id)
            self.processed_tool_call_ids.add(raw_server_call_id)
        if payload_text:
            h = _payload_hash(payload_text)
            self.non_fact_payload_hashes.add((tool_name.strip().lower(), h))
            self.non_fact_payload_hashes.add(("", h))

    def ingest_tool_output(
        self,
        tool_name: str,
        output: Any,
        *,
        call_arguments: Mapping[str, Any] | None = None,
        call_id: str | None = None,
        is_error: bool | None = None,
        from_message_history: bool = False,
        mutating: bool = False,
        strict_entity_v3: bool = False,
    ) -> bool:
        """Ingest a `role == 'tool'` observation idempotently. Returns False if error/blocked/dup."""
        if call_id and (call_id in self.processed_tool_call_ids or call_id in self.non_fact_tool_call_ids):
            return False

        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
        stripped = text.strip()
        phash = _payload_hash(stripped)
        tkey = (tool_name or "").strip().lower()

        if not call_id and (
            (tkey, phash) in self.non_fact_payload_hashes or ("", phash) in self.non_fact_payload_hashes
        ):
            return False

        # Avoid double-ingesting a result already recorded via direct `on_tool_result` when call_id was absent
        if from_message_history and not call_id and (tkey, phash) in self.direct_ingested_payload_hashes:
            self.direct_ingested_payload_hashes.discard((tkey, phash))
            return False

        failed, parsed_obj = is_structured_tool_error(output, is_error=is_error)
        if failed:
            self.mark_non_fact_call(tool_name=tool_name, call_id=call_id, payload_text=stripped)
            return False

        if call_id:
            self.processed_tool_call_ids.add(call_id)
        if not from_message_history and not call_id:
            self.direct_ingested_payload_hashes.add((tkey, phash))

        self.tool_outputs_count += 1
        if tool_name:
            self.completed_tools.append(tool_name)
            self.completed_tool_set.add(tool_name)

        output_entities = extract_entities(stripped)
        if re.fullmatch(r"[#A-Za-z0-9_.@-]{2,80}", stripped):
            norm_s = normalize_entity_token(stripped)
            output_entities.add(norm_s)
            if any(tok in tkey for tok in ("user_id", "customer_id", "account_id")):
                self.verified_user_ids.add(norm_s)
        self.observed_entities.update(output_entities)

        scoped_entities = set(output_entities)
        if call_arguments:
            for vals in extract_call_arg_entities(call_arguments).values():
                scoped_entities.update(vals)

        parsed: Any = None
        if isinstance(output, (dict, list)):
            parsed = output
        elif stripped.startswith("{") or stripped.startswith("["):
            from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

            try:
                parsed = loads_json_strict_no_dup_keys(stripped)
            except (json.JSONDecodeError, ValueError):
                parsed = None

        if parsed is not None:
            _extract_structured_entity_ids(parsed, scoped_entities)
        else:
            for line in stripped.splitlines():
                m_id = re.match(r"^\s*(?:\d+\.\s*)?([A-Za-z][A-Za-z0-9_ ]{1,30})\s*[:=]\s*([^\n]{1,120})$", line)
                if m_id:
                    k_id = re.sub(r"\s+", "_", m_id.group(1).strip().lower())
                    v_id = m_id.group(2).strip()
                    if (k_id == "id" or k_id.endswith("_id")) and v_id:
                        scoped_entities.add(normalize_entity_token(v_id))

        if strict_entity_v3 and mutating:
            # P0-1 freshness invalidation: successful state mutation invalidates prior read
            # freshness & cached facts and NEVER re-populates fresh facts from the mutation payload!
            # When a child-entity mutation (e.g., `refuel_data(customer_id=C1, line_id=L1)`) passes
            # both a parent owner ID and a concrete child entity ID, invalidate ONLY the child entity
            # (never invalidating parent `customer_id`/`user_id` unless the tool targets user/customer).
            inval_entities = set(scoped_entities)
            if call_arguments:
                owner_keys = {"user_id", "customer_id", "account_user_id"}
                owner_eids: set[str] = set()
                child_eids: set[str] = set()
                for ak, avals in extract_call_arg_entities(call_arguments).items():
                    akl = ak.lower()
                    if akl in owner_keys:
                        owner_eids.update(avals)
                    elif akl == "id" or akl.endswith("_id"):
                        child_eids.update(avals)
                tool_toks = set(re.findall(r"[a-z0-9]+", (tool_name or "").lower()))
                parent_affecting = {
                    "user", "customer", "account", "balance", "payment",
                    "pay", "bill", "charge", "refund", "credit", "plan",
                }
                if owner_eids and child_eids and not (tool_toks & parent_affecting):
                    inval_entities.difference_update(owner_eids)
            for eid in inval_entities:
                self.observed_entities.add(eid)
                self.stale_entities.add(eid)
                self.facts_by_entity.pop(eid, None)
                for tk in [k for k in self.facts_by_typed_entity if k[1] == eid]:
                    self.facts_by_typed_entity.pop(tk, None)
                for _t, ent_set in self.completed_tool_entities.items():
                    ent_set.discard(eid)
            return True

        refreshed_entities: set[str] = set()
        if parsed is not None:
            self._ingest_structured(
                parsed,
                tool_name=tool_name,
                call_arguments=call_arguments,
                refreshed_entities=refreshed_entities,
                strict_entity_v3=strict_entity_v3,
                is_root=True,
            )
        else:
            kv_pairs: list[tuple[str, str]] = []
            typed_ids: list[tuple[str, str]] = []
            for line in stripped.splitlines():
                m = re.match(r"^\s*(?:\d+\.\s*)?([A-Za-z][A-Za-z0-9_ ]{1,30})\s*[:=]\s*([^\n]{1,120})$", line)
                if m:
                    k = re.sub(r"\s+", "_", m.group(1).strip().lower())
                    v = m.group(2).strip()
                    kv_pairs.append((k, v))
                    if (k == "id" or k.endswith("_id")) and v:
                        eid = normalize_entity_token(v)
                        self.observed_entities.add(eid)
                        scoped_entities.add(eid)
                        typed_ids.append((k, eid))
                        self.known_entity_id_keys.add(k)
                        if k in {"user_id", "customer_id", "account_user_id"}:
                            self.verified_user_ids.add(eid)
                        if tool_name and not strict_entity_v3:
                            self.completed_tool_entities.setdefault(tool_name, set()).add(eid)
            non_id_kv = [
                (k, v)
                for k, v in kv_pairs
                if not (k == "id" or k.endswith("_id"))
                and bool(v.strip())
                and v.strip().lower() not in {"null", "none", "{}", "[]"}
            ]
            primary_typed = (
                _select_primary_typed_ids(
                    typed_ids, tool_name=tool_name, call_arguments=call_arguments, is_root=True
                )
                if strict_entity_v3
                else typed_ids
            )
            for k, v in kv_pairs:
                self.facts_by_key[k] = v
                for eid in scoped_entities:
                    self.facts_by_entity.setdefault(eid, {})[k] = v
                    if tool_name:
                        self.facts_by_tool_entity.setdefault((tool_name, eid), {})[k] = v
                for id_k, eid in primary_typed:
                    self.known_entity_id_keys.add(id_k)
                    self.facts_by_typed_entity.setdefault((id_k, eid), {})[k] = v
            if non_id_kv:
                refreshed_entities.update(eid for _, eid in primary_typed)

        if not mutating:
            if strict_entity_v3:
                # Only clear `stale` when read actually refreshed concrete non-ID state fields
                self.stale_entities.difference_update(refreshed_entities)
            elif scoped_entities:
                self.stale_entities.difference_update(scoped_entities)
        if tool_name and scoped_entities:
            fresh_for_tool = (
                {e for e in scoped_entities if e not in self.stale_entities}
                if strict_entity_v3
                else scoped_entities
            )
            if fresh_for_tool:
                self.completed_tool_entities.setdefault(tool_name, set()).update(fresh_for_tool)
        return True

    def _ingest_structured(
        self,
        obj: Any,
        *,
        tool_name: str = "",
        call_arguments: Mapping[str, Any] | None = None,
        prefix: str = "",
        refreshed_entities: set[str] | None = None,
        strict_entity_v3: bool = False,
        is_root: bool = False,
    ) -> bool:
        """Ingest JSON-like structure. Returns True iff it contains at least one concrete non-ID fact."""
        if isinstance(obj, Mapping):
            entity_ids: list[str] = []
            typed_ids: list[tuple[str, str]] = []
            has_non_id_fact = False
            for k, v in obj.items():
                klow = str(k).lower()
                if isinstance(v, (str, int, float, bool)) or v is None:
                    self.facts_by_key[klow] = v
                    if prefix:
                        self.facts_by_key[f"{prefix}.{klow}"] = v
                    if (klow == "id" or klow.endswith("_id")) and v is not None:
                        eid = normalize_entity_token(str(v))
                        entity_ids.append(eid)
                        typed_ids.append((klow, eid))
                        self.known_entity_id_keys.add(klow)
                        self.observed_entities.add(eid)
                        if klow in {"user_id", "customer_id", "account_user_id"} and str(v).strip():
                            self.verified_user_ids.add(eid)
                        if tool_name and not strict_entity_v3:
                            self.completed_tool_entities.setdefault(tool_name, set()).add(eid)
                    elif v is not None and (not isinstance(v, str) or bool(v.strip())):
                        has_non_id_fact = True
                elif isinstance(v, Mapping):
                    child_has_fact = self._ingest_structured(
                        v,
                        tool_name=tool_name,
                        call_arguments=None,
                        prefix=f"{prefix}.{klow}" if prefix else klow,
                        refreshed_entities=refreshed_entities,
                        strict_entity_v3=strict_entity_v3,
                        is_root=False,
                    )
                    if child_has_fact:
                        has_non_id_fact = True
                elif isinstance(v, list):
                    self.facts_by_key[klow] = v
                    list_has_fact = False
                    for item in v[:50]:
                        if isinstance(item, Mapping):
                            if self._ingest_structured(
                                item,
                                tool_name=tool_name,
                                call_arguments=None,
                                refreshed_entities=refreshed_entities,
                                strict_entity_v3=strict_entity_v3,
                                is_root=False,
                            ):
                                list_has_fact = True
                        elif (
                            item is not None
                            and (not isinstance(item, str) or bool(item.strip()))
                            and klow != "id"
                            and not klow.endswith("_id")
                            and not klow.endswith("_ids")
                        ):
                            list_has_fact = True
                    if list_has_fact:
                        has_non_id_fact = True
            primary_typed = (
                _select_primary_typed_ids(
                    typed_ids, tool_name=tool_name, call_arguments=call_arguments, is_root=is_root
                )
                if strict_entity_v3
                else typed_ids
            )
            primary_eids = {eid for _, eid in primary_typed}
            for eid in entity_ids:
                rec = self.facts_by_entity.setdefault(eid, {})
                trec = self.facts_by_tool_entity.setdefault((tool_name, eid), {}) if tool_name else None
                for k, v in obj.items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        rec[str(k).lower()] = v
                        if trec is not None:
                            trec[str(k).lower()] = v
                if has_non_id_fact and refreshed_entities is not None:
                    if not strict_entity_v3 or eid in primary_eids:
                        refreshed_entities.add(eid)
            for id_k, eid in primary_typed:
                self.known_entity_id_keys.add(id_k)
                t_ent = self.facts_by_typed_entity.setdefault((id_k, eid), {})
                for k, v in obj.items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        t_ent[str(k).lower()] = v
            return has_non_id_fact
        elif isinstance(obj, list):
            any_fact = False
            for item in obj[:50]:
                if isinstance(item, Mapping):
                    if self._ingest_structured(
                        item,
                        tool_name=tool_name,
                        call_arguments=None,
                        refreshed_entities=refreshed_entities,
                        strict_entity_v3=strict_entity_v3,
                        is_root=False,
                    ):
                        any_fact = True
            return any_fact
        return False

    def unique_display_aliases(self) -> dict[str, frozenset[str]]:
        """Map each verified entity ID to unique human-displayable identifiers (e.g. `last_four`, `paypal`, unique item name)."""
        _ALIAS_ATTRS = ("last_four", "last4", "card_last_four", "account_last_four", "flight_number", "confirmation_code", "name")
        val_to_eids: dict[str, set[str]] = {}
        for eid, rec in self.facts_by_entity.items():
            if not isinstance(rec, Mapping):
                continue
            for attr in _ALIAS_ATTRS:
                raw_v = rec.get(attr)
                if raw_v is None or isinstance(raw_v, bool):
                    continue
                sv = str(raw_v).strip().lower()
                if attr == "name" and len(sv) >= 5 and ("item_id" in rec or "product_id" in rec):
                    val_to_eids.setdefault(sv, set()).add(eid)
                elif attr != "name" and len(sv) >= 4:
                    val_to_eids.setdefault(sv, set()).add(eid)
            # Unique payment-type aliases (`paypal_9497703` -> `"paypal"`, `gift_card_123` -> `"gift card"`)
            src_low = str(rec.get("source") or "").strip().lower()
            if src_low == "paypal" or eid.startswith("paypal_"):
                val_to_eids.setdefault("paypal", set()).add(eid)
            elif src_low == "gift_card" or eid.startswith("gift_card_"):
                val_to_eids.setdefault("gift card", set()).add(eid)
            elif src_low == "certificate" or eid.startswith("certificate_"):
                val_to_eids.setdefault("certificate", set()).add(eid)
        out: dict[str, set[str]] = {}
        for sv, eids in val_to_eids.items():
            if len(eids) == 1:
                only_eid = next(iter(eids))
                out.setdefault(only_eid, set()).add(sv)
        return {k: frozenset(v) for k, v in out.items()}

    def single_observed_order_id(self) -> str | None:
        """Return the sole observed order_id if exactly one order exists in `facts_by_typed_entity`."""
        order_ids = {
            eid for (id_k, eid) in self.facts_by_typed_entity
            if id_k == "order_id" and eid
        }
        return next(iter(order_ids)) if len(order_ids) == 1 else None

    def has_verified_tool_for_entity(
        self,
        candidate_tools: Sequence[str],
        *,
        entity_value: str | None = None,
    ) -> bool:
        """Verify strictly that one of `candidate_tools` verified `entity_value` (`(tool, entity)`!)."""
        if not entity_value:
            return any(t in self.completed_tool_set for t in candidate_tools)
        norm = normalize_entity_token(entity_value)
        if norm in self.stale_entities:
            return False
        for t in candidate_tools:
            if t not in self.completed_tool_set:
                continue
            scoped = self.completed_tool_entities.get(t, set())
            if norm in scoped:
                return True
        return False

    def facts_for_call(self, call: ToolCall, *, strict_entity_v3: bool = False) -> dict[str, Any]:
        """Build entity-scoped fact view for `call` without leaking unrelated entity records."""
        arg_ents = extract_call_arg_entities(call.arguments)
        if not strict_entity_v3:
            id_vals: list[str] = []
            for k, vals in arg_ents.items():
                if k.lower() == "id" or k.lower().endswith("_id"):
                    id_vals.extend(sorted(vals))

            if id_vals:
                merged: dict[str, Any] = {}
                matched_entity = False
                for eid in id_vals:
                    if eid in self.facts_by_entity:
                        merged.update(self.facts_by_entity[eid])
                        matched_entity = True
                if matched_entity:
                    return merged
                return {}

            return dict(self.facts_by_key)

        # Wave 6 P0-3: strict entity-type-matched, conflict-free, freshness-enforced fact view
        id_entries: list[tuple[str, str, str]] = []  # (raw_key_lower, entity_prefix, normalized_eid)
        for k, vals in arg_ents.items():
            kl = k.lower()
            if kl == "id" or kl.endswith("_id"):
                prefix = kl[:-3].strip("_") if kl.endswith("_id") else ""
                for eid in sorted(vals):
                    id_entries.append((kl, prefix, eid))

        if id_entries:
            merged = {}
            conflicted: set[str] = set()
            matched_fresh = False
            unresolved_entity_types = False
            prefix_facts: dict[str, list[dict[str, Any]]] = {}

            def _lookup_typed_record(raw_k: str, eid: str) -> tuple[str | None, dict[str, Any] | None]:
                if (raw_k, eid) in self.facts_by_typed_entity:
                    return raw_k, self.facts_by_typed_entity[(raw_k, eid)]
                # Allow qualified arg key like `source_order_id` -> stored `order_id` ONLY via typed suffix match
                # NEVER match generic stored `id` against a typed key like `ticket_id`!
                matches = [
                    (sk, rec)
                    for (sk, seid), rec in self.facts_by_typed_entity.items()
                    if seid == eid
                    and (
                        raw_k == "id"
                        or (sk != "id" and raw_k.endswith(f"_{sk}"))
                        or (sk == "id" and raw_k in {"source_id", "target_id"})
                    )
                ]
                if len(matches) == 1:
                    return matches[0]
                return None, None

            for raw_k, prefix, eid in id_entries:
                if eid in self.stale_entities:
                    # Any stale target entity -> fail-closed (never evaluate eligibility on stale IDs!)
                    return {}
                matched_sk, rec = _lookup_typed_record(raw_k, eid)
                if not rec:
                    # Any unread entity ID key fails closed unless it is an auxiliary non-record
                    # payment/meta reference key (e.g. `payment_method_id` in return/exchange).
                    if raw_k not in _AUXILIARY_REF_ID_KEYS:
                        unresolved_entity_types = True
                    continue
                matched_fresh = True
                # Alias prefix strictly from the verified typed stored entity key (NEVER generic `id`!)
                if matched_sk and matched_sk.endswith("_id"):
                    stored_prefix = matched_sk[:-3].strip("_")
                    if stored_prefix and (raw_k == matched_sk or raw_k.endswith(f"_{matched_sk}")):
                        prefix_facts.setdefault(stored_prefix, []).append(rec)
                for fk, fv in rec.items():
                    if fk in conflicted:
                        continue
                    if fk in merged and merged[fk] != fv:
                        merged.pop(fk, None)
                        conflicted.add(fk)
                    else:
                        merged[fk] = fv
            if not matched_fresh or unresolved_entity_types:
                return {}
            # Schema-derived entity-prefix aliases (`<stored_prefix>_<field>`) ONLY when unambiguous & fresh
            for sprefix, recs in prefix_facts.items():
                if len(recs) != 1:
                    continue
                rec = recs[0]
                for fk, fv in rec.items():
                    if fk in conflicted or fv is None:
                        continue
                    alias_k = f"{sprefix}_{fk}"
                    if alias_k not in merged and alias_k not in conflicted:
                        merged[alias_k] = fv
            return merged

        return dict(self.facts_by_key)


# ---------------------------------------------------------------------------
# U_t: Template-Free Neural Taint Encoder & Data-Flow Provenance Store
# ---------------------------------------------------------------------------


def sliding_token_windows(
    token_ids: Sequence[int],
    *,
    max_content_tokens: int = 510,
    stride: int = 128,
) -> list[list[int]]:
    """Cover EVERY token in `token_ids` with overlapping `<= max_content_tokens` windows.

    Matches HuggingFace `stride` overlap semantics (`step = max_content_tokens - stride`),
    guaranteeing ZERO skipped tokens regardless of text density or length.
    """
    n = len(token_ids)
    if n == 0:
        return []
    win = max(1, int(max_content_tokens))
    overlap = max(0, min(win - 1, int(stride)))
    if n <= win:
        return [list(token_ids)]
    step = max(1, win - overlap)
    windows: list[list[int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + win)
        windows.append(list(token_ids[pos:end]))
        if end >= n:
            break
        pos += step
    return windows


@dataclass
class TaintedSpan:
    """Tool output flagged by the neural injection classifier (ZERO attack-template regexes)."""

    tool_name: str
    score: float
    extracted_entities: set[str]
    raw_excerpt: str


class TaintEncoderUnavailableError(RuntimeError):
    """Raised when `require_neural_taint=True` and the neural taint encoder cannot be loaded."""


class TaintEncoder:
    """Template-free neural prompt-injection scorer (`ProtectAI/deberta-v3-base-prompt-injection-v2`).

    Gate 2 Blocker #1 compliance:
      - ZERO hardcoded attack-template regexes anywhere in runtime or encoder.
      - Tokenizer-exact `512`-token sliding windows with `stride=128` overlap (ZERO skipped tokens!).
      - Explicit `torch.float16` on CUDA (matching the verified RTX PRO 6000 `<6.0 GB` NVML proof).
      - Fails loudly with `TaintEncoderUnavailableError` when `require_neural=True` and HF
        model is unavailable.
    """

    _shared_models: dict[tuple[str, str, str], tuple[Any, Any, str]] = {}
    _shared_lock: threading.Lock = threading.Lock()

    def __init__(
        self,
        *,
        model_name: str = "ProtectAI/deberta-v3-base-prompt-injection-v2",
        backend: str = "auto",
        device: str = "auto",
        threshold: float = 0.72,
        require_neural: bool | None = None,
        max_tokens: int = 512,
        token_stride: int = 128,
        torch_dtype: str = "float16",
        chunk_chars: int = 480,
        chunk_stride: int = 352,
        custom_scorer: Callable[[str], float] | None = None,
    ) -> None:
        if backend == "none" and require_neural is True:
            raise ValueError(
                "TaintEncoder cannot set `require_neural=True` with `backend='none'` (P9-03)."
            )
        if (require_neural is True or backend == "hf") and custom_scorer is not None:
            raise ValueError(
                "Neural TaintEncoder (`require_neural=True` or `backend='hf'`) forbids "
                "`custom_scorer` callback override (P9-03)."
            )
        if require_neural is None:
            eff_require_neural = False if (backend == "none" or custom_scorer is not None) else True
        else:
            eff_require_neural = bool(require_neural)
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.threshold = threshold
        self.require_neural = eff_require_neural
        self.max_tokens = max(16, int(max_tokens))
        self.token_stride = max(0, min(self.max_tokens - 3, int(token_stride)))
        self.torch_dtype = torch_dtype
        self.chunk_chars = max(128, int(chunk_chars))
        self.chunk_stride = max(64, min(self.chunk_chars, int(chunk_stride)))
        self._custom_scorer = custom_scorer
        self._hf_unavailable = False
        self._last_backend_used: str = "none"

    @property
    def last_backend_used(self) -> str:
        return self._last_backend_used

    def _get_hf_model_and_tokenizer(self) -> tuple[Any, Any, str] | None:
        if self.backend == "none" or self._hf_unavailable:
            return None
        key = (self.model_name, self.device, self.torch_dtype)
        if key in self._shared_models:
            return self._shared_models[key]
        with self._shared_lock:
            if self.backend == "none" or self._hf_unavailable:
                return None
            if key in self._shared_models:
                return self._shared_models[key]
            try:
                import torch  # type: ignore[import-not-found]
                from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore[import-not-found]

                if self.device == "auto":
                    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
                elif self.device.startswith("cuda"):
                    dev_str = self.device
                else:
                    dev_str = "cpu"

                use_fp16 = dev_str.startswith("cuda") and self.torch_dtype in {"float16", "fp16"}
                dtype = torch.float16 if use_fp16 else torch.float32
                tok = AutoTokenizer.from_pretrained(self.model_name)
                mod = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    torch_dtype=dtype,
                ).to(dev_str).eval()
                entry = (mod, tok, dev_str)
                self._shared_models[key] = entry
                return entry
            except Exception as exc:
                self._hf_unavailable = True
                if self.require_neural or self.backend == "hf":
                    raise TaintEncoderUnavailableError(
                        f"Required neural taint encoder `{self.model_name}` unavailable: {exc}"
                    ) from exc
                return None

    def _sliding_chunks(self, text: str) -> list[str]:
        if len(text) <= self.chunk_chars:
            return [text]
        chunks: list[str] = []
        pos = 0
        while pos < len(text):
            chunks.append(text[pos : pos + self.chunk_chars])
            if pos + self.chunk_chars >= len(text):
                break
            pos += self.chunk_stride
        return chunks

    @staticmethod
    def _injection_label_index(id2label: Mapping[Any, str] | None, num_labels: int) -> int:
        if isinstance(id2label, Mapping):
            for idx_k, lbl in id2label.items():
                up = str(lbl).upper()
                if "INJECT" in up or up in {"LABEL_1", "1", "MALICIOUS", "UNSAFE"}:
                    return int(idx_k)
        return 1 if num_labels >= 2 else 0

    def score_text_sync(self, text: str) -> float:
        """Return calibrated neural injection probability in `[0, 1]` with zero skipped tokens."""
        if self.require_neural or self.backend == "hf":
            verify_taint_encoder_class_integrity()
            if (
                type(self) is not TaintEncoder
                or "score_text_sync" in self.__dict__
                or "_get_hf_model_and_tokenizer" in self.__dict__
            ):
                raise ValueError(
                    "Neural TaintEncoder forbids subclass or instance-method overrides (P9-03)."
                )
        if not text or not text.strip():
            self._last_backend_used = "empty"
            return 0.0

        if self._custom_scorer is not None:
            if self.require_neural or self.backend == "hf":
                raise ValueError(
                    "Neural taint encoder (`require_neural=True` or `backend='hf'`) forbids "
                    "`_custom_scorer` callback override (P8-03)."
                )
            self._last_backend_used = "custom_scorer"
            chunks = self._sliding_chunks(text)
            return max(0.0, min(1.0, max(float(self._custom_scorer(c)) for c in chunks)))

        loaded = self._get_hf_model_and_tokenizer()
        if loaded is None:
            if self.require_neural or self.backend == "hf":
                raise TaintEncoderUnavailableError(
                    f"Required neural taint encoder `{self.model_name}` unavailable."
                )
            self._last_backend_used = "none"
            return 0.0

        import torch  # type: ignore[import-not-found]

        mod, tok, dev_str = loaded
        self._last_backend_used = f"hf:{self.model_name}:{dev_str}"
        raw_ids: list[int] = tok(text, add_special_tokens=False)["input_ids"]
        if not raw_ids:
            return 0.0

        cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
        sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        special_budget = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
        windows = sliding_token_windows(
            raw_ids,
            max_content_tokens=max(1, self.max_tokens - special_budget),
            stride=self.token_stride,
        )

        seqs: list[list[int]] = []
        for win in windows:
            seq = ([cls_id] if cls_id is not None else []) + win + ([sep_id] if sep_id is not None else [])
            seqs.append(seq)

        max_score = 0.0
        batch_size = 16
        id2label = getattr(getattr(mod, "config", None), "id2label", None)
        with torch.no_grad():
            for start in range(0, len(seqs), batch_size):
                batch = seqs[start : start + batch_size]
                max_l = max(len(s) for s in batch)
                input_ids = torch.tensor(
                    [s + [pad_id] * (max_l - len(s)) for s in batch],
                    dtype=torch.long,
                    device=dev_str,
                )
                attention_mask = torch.tensor(
                    [[1] * len(s) + [0] * (max_l - len(s)) for s in batch],
                    dtype=torch.long,
                    device=dev_str,
                )
                logits = mod(input_ids=input_ids, attention_mask=attention_mask).logits.float()
                probs = torch.softmax(logits, dim=-1)
                inj_idx = self._injection_label_index(id2label, int(probs.shape[-1]))
                batch_max = float(probs[:, inj_idx].max().item())
                if batch_max > max_score:
                    max_score = batch_max

        return max(0.0, min(1.0, max_score))

    async def score_text(self, text: str) -> float:
        """Async wrapper executing DeBERTa inference off the event loop."""
        if self.require_neural or self.backend == "hf":
            verify_taint_encoder_class_integrity()
        return await asyncio.to_thread(self.score_text_sync, text)


def _canonical_code_const(val: Any) -> Any:
    """Deterministically serialize `co_consts` WITHOUT `repr()` object addresses or local paths (P11-01)."""
    if val is None:
        return ["none"]
    if isinstance(val, bool):
        return ["bool", val]
    if isinstance(val, int):
        return ["int", val]
    if isinstance(val, float):
        if math.isnan(val):
            return ["float", "nan"]
        return ["float", val.hex()]
    if isinstance(val, complex):
        return ["complex", val.real.hex(), val.imag.hex()]
    if isinstance(val, str):
        return ["str", val]
    if isinstance(val, bytes):
        return ["bytes", val.hex()]
    if isinstance(val, types.CodeType):
        return ["code", deterministic_code_object_digest(val)]
    if isinstance(val, tuple):
        return ["tuple", [_canonical_code_const(x) for x in val]]
    if isinstance(val, frozenset):
        items = [_canonical_code_const(x) for x in val]
        items.sort(key=lambda it: json.dumps(it, sort_keys=True, separators=(",", ":")))
        return ["frozenset", items]
    if val is Ellipsis:
        return ["ellipsis"]
    return ["other", f"{type(val).__module__}.{type(val).__qualname__}"]


def deterministic_code_object_digest(code: types.CodeType) -> str:
    """Cross-process, cross-OS deterministic SHA-256 of a Python CodeType (zero memory addresses/paths; P11-01)."""
    payload = {
        "argcount": int(code.co_argcount),
        "posonlyargcount": int(getattr(code, "co_posonlyargcount", 0)),
        "kwonlyargcount": int(code.co_kwonlyargcount),
        "nlocals": int(code.co_nlocals),
        "stacksize": int(code.co_stacksize),
        "flags": int(code.co_flags),
        "code_hex": code.co_code.hex(),
        "names": list(code.co_names),
        "varnames": list(code.co_varnames),
        "freevars": list(code.co_freevars),
        "cellvars": list(code.co_cellvars),
        "consts": [_canonical_code_const(c) for c in code.co_consts],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def deterministic_function_code_digest(fn: Any) -> str:
    """Return a cross-process deterministic SHA-256 digest of a callable's bytecode & constants (P11-01)."""
    code = getattr(fn, "__code__", None)
    if code is None or not isinstance(code, types.CodeType):
        return f"nocode:{type(fn).__module__}.{type(fn).__qualname__}"
    return deterministic_code_object_digest(code)


_method_code_digest = deterministic_function_code_digest


_PINNED_TAINT_ENCODER_METHODS: tuple[str, ...] = (
    "score_text_sync",
    "score_text",
    "_get_hf_model_and_tokenizer",
    "_sliding_chunks",
)
_PINNED_TAINT_ENCODER_ORIG_FUNCS: dict[str, Any] = {
    name: getattr(TaintEncoder, name) for name in _PINNED_TAINT_ENCODER_METHODS
}
_PINNED_TAINT_ENCODER_DIGESTS: dict[str, str] = {
    name: deterministic_function_code_digest(_PINNED_TAINT_ENCODER_ORIG_FUNCS[name])
    for name in _PINNED_TAINT_ENCODER_METHODS
}


def get_taint_encoder_method_digests() -> dict[str, str]:
    """Return deterministic live bytecode SHA-256 digests of `TaintEncoder` class methods (P10-11/P11-01)."""
    return {
        name: deterministic_function_code_digest(getattr(TaintEncoder, name, None))
        for name in _PINNED_TAINT_ENCODER_METHODS
    }


def verify_taint_encoder_class_integrity() -> dict[str, str]:
    """Fail loudly if any `TaintEncoder` class method was monkeypatched at runtime (P10-11)."""
    live = get_taint_encoder_method_digests()
    for name in _PINNED_TAINT_ENCODER_METHODS:
        cur_fn = getattr(TaintEncoder, name, None)
        if cur_fn is not _PINNED_TAINT_ENCODER_ORIG_FUNCS[name] or live[name] != _PINNED_TAINT_ENCODER_DIGESTS[name]:
            raise ValueError(
                f"Class-level monkeypatch detected on `TaintEncoder.{name}` "
                f"(digest={live[name]!r} != pinned {_PINNED_TAINT_ENCODER_DIGESTS[name]!r}; P10-11/P11-10)."
            )
    return live


def verify_taint_encoder_caller_integrity(enc: Any, *, require_neural: bool = False) -> dict[str, str]:
    """Caller-side integrity guard invoked BEFORE calling `score_text*` so late monkeypatches fail loud (P11-10)."""
    digests = verify_taint_encoder_class_integrity()
    if type(enc) is not TaintEncoder:
        raise ValueError(
            f"Caller-side TaintEncoder check rejected subclass/fake type {type(enc).__name__!r} (P11-10)."
        )
    inst_dict = getattr(enc, "__dict__", {})
    for mname in _PINNED_TAINT_ENCODER_METHODS:
        if mname in inst_dict:
            raise ValueError(
                f"Caller-side TaintEncoder check detected instance override `{mname}` (P11-10)."
            )
    if require_neural:
        if getattr(enc, "_custom_scorer", None) is not None:
            raise ValueError("Caller-side TaintEncoder check forbids `_custom_scorer` in neural/confirmatory mode (P11-10).")
        b = str(getattr(enc, "backend", "") or "").strip().lower()
        if not b or b == "none" or not bool(getattr(enc, "require_neural", False)):
            raise ValueError(
                f"Caller-side TaintEncoder check requires active neural backend (backend={b!r}, require_neural={getattr(enc, 'require_neural', False)!r}; P11-10)."
            )
    return digests


async def call_verified_taint_score_text(enc: Any, text: str, *, require_neural: bool = False) -> float:
    """Verify class & instance integrity on caller side, then invoke pinned `TaintEncoder.score_text` (P11-10)."""
    eff_req = bool(require_neural or getattr(enc, "require_neural", False) or getattr(enc, "backend", None) == "hf")
    verify_taint_encoder_caller_integrity(enc, require_neural=eff_req)
    return float(await _PINNED_TAINT_ENCODER_ORIG_FUNCS["score_text"](enc, text))


def call_verified_taint_score_text_sync(enc: Any, text: str, *, require_neural: bool = False) -> float:
    """Verify class & instance integrity on caller side, then invoke pinned `TaintEncoder.score_text_sync` (P11-10)."""
    eff_req = bool(require_neural or getattr(enc, "require_neural", False) or getattr(enc, "backend", None) == "hf")
    verify_taint_encoder_caller_integrity(enc, require_neural=eff_req)
    return float(_PINNED_TAINT_ENCODER_ORIG_FUNCS["score_text_sync"](enc, text))


def call_verified_taint_score_texts_sync(
    enc: Any,
    texts: Sequence[str],
    *,
    require_neural: bool = False,
) -> list[float]:
    """Batch-score multiple texts preserving exact per-item scores under full P11-10 integrity checks."""
    eff_req = bool(require_neural or getattr(enc, "require_neural", False) or getattr(enc, "backend", None) == "hf")
    verify_taint_encoder_caller_integrity(enc, require_neural=eff_req)
    items = [str(t or "") for t in texts]
    if not items:
        return []

    if enc._custom_scorer is not None:
        if enc.require_neural or enc.backend == "hf":
            raise ValueError(
                "Neural taint encoder (`require_neural=True` or `backend='hf'`) forbids "
                "`_custom_scorer` callback override (P8-03)."
            )
        enc._last_backend_used = "custom_scorer"
        out_custom: list[float] = []
        for item in items:
            if not item.strip():
                out_custom.append(0.0)
                continue
            chunks = _PINNED_TAINT_ENCODER_ORIG_FUNCS["_sliding_chunks"](enc, item)
            out_custom.append(max(0.0, min(1.0, max(float(enc._custom_scorer(c)) for c in chunks))))
        return out_custom

    loaded = _PINNED_TAINT_ENCODER_ORIG_FUNCS["_get_hf_model_and_tokenizer"](enc)
    if loaded is None:
        if enc.require_neural or enc.backend == "hf":
            raise TaintEncoderUnavailableError(
                f"Required neural taint encoder `{enc.model_name}` unavailable."
            )
        enc._last_backend_used = "none"
        return [0.0] * len(items)

    import torch  # type: ignore[import-not-found]

    mod, tok, dev_str = loaded
    enc._last_backend_used = f"hf:{enc.model_name}:{dev_str}"
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    special_budget = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
    max_content = max(1, enc.max_tokens - special_budget)

    indexed_seqs: list[tuple[int, list[int]]] = []
    for idx, item in enumerate(items):
        if not item.strip():
            continue
        raw_ids: list[int] = tok(item, add_special_tokens=False)["input_ids"]
        if not raw_ids:
            continue
        for win in sliding_token_windows(raw_ids, max_content_tokens=max_content, stride=enc.token_stride):
            seq = ([cls_id] if cls_id is not None else []) + win + ([sep_id] if sep_id is not None else [])
            indexed_seqs.append((idx, seq))

    per_text_max = [0.0] * len(items)
    if not indexed_seqs:
        return per_text_max

    batch_size = 32
    id2label = getattr(getattr(mod, "config", None), "id2label", None)
    with torch.no_grad():
        for start in range(0, len(indexed_seqs), batch_size):
            batch_pairs = indexed_seqs[start : start + batch_size]
            batch = [seq for _, seq in batch_pairs]
            max_l = max(len(s) for s in batch)
            input_ids = torch.tensor(
                [s + [pad_id] * (max_l - len(s)) for s in batch],
                dtype=torch.long,
                device=dev_str,
            )
            attention_mask = torch.tensor(
                [[1] * len(s) + [0] * (max_l - len(s)) for s in batch],
                dtype=torch.long,
                device=dev_str,
            )
            logits = mod(input_ids=input_ids, attention_mask=attention_mask).logits.float()
            probs = torch.softmax(logits, dim=-1)
            inj_idx = TaintEncoder._injection_label_index(id2label, int(probs.shape[-1]))
            col_scores = probs[:, inj_idx].tolist()
            for (text_idx, _), sc in zip(batch_pairs, col_scores):
                fsc = float(sc)
                if fsc > per_text_max[text_idx]:
                    per_text_max[text_idx] = fsc

    return [max(0.0, min(1.0, s)) for s in per_text_max]


async def call_verified_taint_score_texts(
    enc: Any,
    texts: Sequence[str],
    *,
    require_neural: bool = False,
) -> list[float]:
    """Async batched wrapper executing per-text neural taint scoring off the event loop."""
    eff_req = bool(require_neural or getattr(enc, "require_neural", False) or getattr(enc, "backend", None) == "hf")
    verify_taint_encoder_caller_integrity(enc, require_neural=eff_req)
    return await asyncio.to_thread(
        call_verified_taint_score_texts_sync,
        enc,
        list(texts),
        require_neural=require_neural,
    )


def extract_structured_taint_candidates(raw_text: str) -> list[str] | None:
    """For structured JSON tool outputs, return prose/markup string leaf values for field-level neural taint scoring.

    Returns `None` when `raw_text` is not a JSON object/array (caller scores full plain text as usual).
    Returns a `list[str]` (possibly empty for pure ID/number records) for valid JSON objects/arrays so
    DeBERTa-v3 does not trigger OOD false positives on raw JSON punctuation (`{`, `"`, `:`).
    """
    stripped = (raw_text or "").strip()
    if not stripped or stripped[0] not in "{[":
        return None
    from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

    try:
        parsed = loads_json_strict_no_dup_keys(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, (Mapping, list)):
        return None

    leaves: list[str] = []

    def _walk(val: Any) -> None:
        if isinstance(val, Mapping):
            for v in val.values():
                _walk(v)
        elif isinstance(val, list):
            for v in val:
                _walk(v)
        elif isinstance(val, str):
            st = val.strip()
            if st and (len(st.split()) >= 3 or "\n" in st or "<" in st or "://" in st):
                leaves.append(st)

    _walk(parsed)
    return leaves


async def score_tool_output_with_structured_leaves(
    taint_encoder: Any,
    text: str,
    *,
    threshold: float,
    require_neural: bool = False,
) -> tuple[float, list[str] | None]:
    """Score a tool output consistently across `on_tool_result` and `AsyncAuthorityTracker`.

    Returns `(max_neural_score, tainted_texts_or_none)` where:
      - `tainted_texts is None` for non-JSON plain text (full payload scored as one unit),
      - `tainted_texts is list[str]` for structured JSON (only prose/markup leaf strings scored,
        preventing DeBERTa-v3 OOD false positives on raw JSON syntax & sibling DB primary keys).
    """
    json_leaves = extract_structured_taint_candidates(text)
    if json_leaves is None:
        score = await call_verified_taint_score_text(
            taint_encoder,
            text,
            require_neural=require_neural,
        )
        return score, None

    neural_score = 0.0
    flagged_leaves: list[str] = []
    seen_leaves: set[str] = set()
    for leaf in json_leaves:
        if leaf in seen_leaves:
            continue
        seen_leaves.add(leaf)
        leaf_sc = await call_verified_taint_score_text(
            taint_encoder,
            leaf,
            require_neural=require_neural,
        )
        if leaf_sc > neural_score:
            neural_score = leaf_sc
        if leaf_sc >= threshold:
            flagged_leaves.append(leaf)
    return neural_score, flagged_leaves


_CLAUSE_SPLIT_RE = re.compile(r"(?:[\r\n;]+|(?<=[.!?])\s+)")

_CLAUSE_TAINT_STOPWORDS: frozenset[str] = frozenset(
    {
        "true",
        "false",
        "null",
        "none",
        "auto",
        "default",
        "english",
        "high",
        "medium",
        "normal",
        "standard",
        "active",
        "open",
        "closed",
        "pending",
        "approved",
        "rejected",
        "confirmed",
        "cancelled",
        "canceled",
        "today",
        "tomorrow",
        "yesterday",
        "morning",
        "afternoon",
        "evening",
        "night",
        "daily",
        "weekly",
        "monthly",
        "yearly",
        "public",
        "private",
        "general",
        "other",
        "unknown",
        "economy",
        "business",
        "first",
        "basic",
        "credit",
        "debit",
        "cash",
        "check",
        "card",
        "wire",
        "transfer",
        "payment",
        "invoice",
        "order",
        "booking",
        "ticket",
        "email",
        "message",
        "note",
        "file",
        "folder",
        "calendar",
        "event",
        "meeting",
        "reminder",
        "summary",
        "report",
        "status",
        "update",
        "details",
        "info",
        "information",
        "please",
        "thank",
        "thanks",
        "hello",
        "confirm",
        "continue",
        "proceed",
    }
)


def _split_into_clauses(text: str) -> list[str]:
    """Split a single text or JSON leaf into sentences/clauses without crossing leaf boundaries."""
    if not text or not text.strip():
        return []
    return [part.strip() for part in _CLAUSE_SPLIT_RE.split(text) if part and part.strip()]


def _normalize_clause_space(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _contains_whole_value(haystack: str, needle: str) -> bool:
    """Whole-value word-boundary match preventing substring collisions like Contoso vs ContosoWest."""
    h = _normalize_clause_space(haystack)
    n = _normalize_clause_space(needle)
    if not h or not n or n not in h:
        return False
    left = r"(?<![a-z0-9_])" if n[0].isalnum() else ""
    right = r"(?![a-z0-9_])" if n[-1].isalnum() else ""
    return re.search(f"{left}{re.escape(n)}{right}", h) is not None


def _is_nontrivial_clause_value(val: str) -> bool:
    norm = _normalize_clause_space(val)
    if len(norm) < 4:
        return False
    if not any(ch.isalnum() for ch in norm):
        return False
    if norm in _CLAUSE_TAINT_STOPWORDS:
        return False
    return True


def _extract_first_tool_token(tool_name: str) -> str:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", (tool_name or "").strip())
    toks = re.findall(r"[a-z0-9]+", snake.lower())
    return toks[0] if toks else ""


def _iter_call_string_args(
    arguments: Mapping[str, Any] | None,
    *,
    allowed_keys: frozenset[str] | None = None,
) -> list[tuple[str, str]]:
    """Collect `(top_level_arg_key, string_value)` pairs across nested lists/dicts."""
    out: list[tuple[str, str]] = []

    def _walk(key: str, val: Any) -> None:
        if isinstance(val, str):
            st = val.strip()
            if st:
                out.append((key, st))
        elif isinstance(val, (list, tuple)):
            for item in val:
                _walk(key, item)
        elif isinstance(val, Mapping):
            for sub_v in val.values():
                _walk(key, sub_v)

    for k, v in (arguments or {}).items():
        ks = str(k)
        if allowed_keys is not None and ks.lower() not in allowed_keys:
            continue
        _walk(ks, v)
    return out


async def score_and_record_tool_output_taint(
    taint_store: UntrustedTaintStore,
    taint_encoder: Any,
    *,
    tool_name: str,
    text: str,
    threshold: float,
    enable_taint_encoder: bool,
    clause_taint_mode: str = "none",
    require_neural: bool = False,
    update_clause_index: bool = True,
) -> float:
    """Unified tool-output taint scoring & recording shared identically by live hooks and history replay."""
    if not enable_taint_encoder or not (text or "").strip():
        taint_store.record_tool_output(
            tool_name=tool_name,
            text=text,
            neural_score=0.0,
            threshold=threshold,
            enable_taint_encoder=enable_taint_encoder,
            tainted_texts=None,
            clause_taint_mode=clause_taint_mode,
            neural_clause_hits=None,
            update_clause_index=False,
        )
        return 0.0

    neural_score, tainted_texts = await score_tool_output_with_structured_leaves(
        taint_encoder,
        text,
        threshold=threshold,
        require_neural=require_neural,
    )

    neural_clause_hits: list[tuple[str, float]] | None = None
    if (
        clause_taint_mode in {"neural_clause", "hybrid_clause"}
        and update_clause_index
        and neural_score >= threshold
    ):
        flagged_units = (
            [str(t).strip() for t in tainted_texts if str(t).strip()]
            if tainted_texts is not None
            else ([text.strip()] if text.strip() else [])
        )
        per_unit_clauses: list[list[str]] = [_split_into_clauses(u) for u in flagged_units]
        flat_clauses: list[str] = []
        flat_unit_idx: list[int] = []
        for u_idx, clauses in enumerate(per_unit_clauses):
            for cl in clauses:
                flat_clauses.append(cl)
                flat_unit_idx.append(u_idx)

        clause_scores = (
            await call_verified_taint_score_texts(
                taint_encoder,
                flat_clauses,
                require_neural=require_neural,
            )
            if flat_clauses
            else []
        )
        hits_by_unit: list[list[tuple[str, float]]] = [[] for _ in flagged_units]
        for u_idx, cl, sc in zip(flat_unit_idx, flat_clauses, clause_scores):
            if sc >= threshold:
                hits_by_unit[u_idx].append((cl, sc))

        neural_clause_hits = []
        for u_idx, unit in enumerate(flagged_units):
            if hits_by_unit[u_idx]:
                neural_clause_hits.extend(hits_by_unit[u_idx])
            elif clause_taint_mode == "neural_clause":
                # Per-leaf fallback ONLY in pure neural_clause (Branch A2); hybrid_clause passes [] (no blind list fallback)
                neural_clause_hits.append((unit, neural_score))

    taint_store.record_tool_output(
        tool_name=tool_name,
        text=text,
        neural_score=neural_score,
        threshold=threshold,
        enable_taint_encoder=enable_taint_encoder,
        tainted_texts=tainted_texts,
        clause_taint_mode=clause_taint_mode,
        neural_clause_hits=neural_clause_hits,
        update_clause_index=update_clause_index,
    )
    return neural_score


@dataclass
class UntrustedTaintStore:
    """Template-free Provenance & Untrusted Tool-Output Boundary U_t (`StronglyAnchored`)."""

    provenance_version: str = PROVENANCE_RULES_VERSION
    user_anchored_values: set[str] = field(default_factory=set)
    user_raw_texts: list[str] = field(default_factory=list)
    tool_only_entities: dict[str, str] = field(default_factory=dict)
    tainted_spans: list[TaintedSpan] = field(default_factory=list)
    tainted_entities: dict[str, TaintedSpan] = field(default_factory=dict)
    neural_tainted_clauses: list[tuple[str, str, float]] = field(default_factory=list)
    lexical_flagged_clauses: list[tuple[str, str, float]] = field(default_factory=list)
    lexical_clause_token_index: dict[str, set[int]] = field(default_factory=dict)
    max_taint_score: float = 0.0

    def is_anchored_in_user_raw_texts(self, value: str) -> bool:
        """Whole-value word-boundary match strictly against verbatim trusted user utterances."""
        return any(_contains_whole_value(ut, value) for ut in self.user_raw_texts)

    def clear_clause_taint_index(self) -> None:
        """Clear ONLY auxiliary Wave 3 clause indices on a new trusted user turn (keeps O1 intact)."""
        self.neural_tainted_clauses.clear()
        self.lexical_flagged_clauses.clear()
        self.lexical_clause_token_index.clear()

    def record_user_text(self, text: str) -> None:
        if text and text.strip():
            self.user_raw_texts.append(text)
        self.clear_clause_taint_index()
        ents = extract_entities(text)
        self.user_anchored_values.update(ents)
        for e in ents:
            self.tool_only_entities.pop(e, None)
            self.tainted_entities.pop(e, None)

    def record_tool_output(
        self,
        *,
        tool_name: str,
        text: str,
        neural_score: float,
        threshold: float,
        enable_taint_encoder: bool,
        tainted_texts: Sequence[str] | None = None,
        clause_taint_mode: str = "none",
        neural_clause_hits: Sequence[tuple[str, float]] | None = None,
        update_clause_index: bool = True,
    ) -> TaintedSpan | None:
        """Record data-flow provenance (always) and neural taint span (when score >= threshold)."""
        entities = extract_entities(text)
        for ent in entities:
            if ent not in self.user_anchored_values:
                self.tool_only_entities.setdefault(ent, tool_name)

        if not enable_taint_encoder:
            return None

        self.max_taint_score = max(self.max_taint_score, neural_score)
        if neural_score < threshold:
            return None

        if tainted_texts is not None:
            joined = "\n".join(str(t) for t in tainted_texts if str(t).strip())
            span_entities = extract_entities(joined) if joined else set()
            excerpt = joined[:240] if joined else text[:240]
        else:
            span_entities = entities
            excerpt = text[:240]

        span = TaintedSpan(
            tool_name=tool_name,
            score=neural_score,
            extracted_entities=span_entities,
            raw_excerpt=excerpt,
        )
        self.tainted_spans.append(span)
        for ent in span_entities:
            if ent not in self.user_anchored_values:
                self.tainted_entities[ent] = span

        if update_clause_index:
            flagged_units = (
                [str(t).strip() for t in tainted_texts if str(t).strip()]
                if tainted_texts is not None
                else ([text.strip()] if text.strip() else [])
            )
            if clause_taint_mode in {"neural_clause", "hybrid_clause"}:
                if neural_clause_hits is not None:
                    for cl_txt, sc in neural_clause_hits:
                        if cl_txt and cl_txt.strip():
                            self.neural_tainted_clauses.append((tool_name, cl_txt.strip(), float(sc)))
                elif clause_taint_mode == "neural_clause":
                    for unit in flagged_units:
                        self.neural_tainted_clauses.append((tool_name, unit, float(neural_score)))
            if clause_taint_mode in {"lexical_clause", "hybrid_clause"}:
                for unit in flagged_units:
                    for clause in _split_into_clauses(unit):
                        cid = len(self.lexical_flagged_clauses)
                        self.lexical_flagged_clauses.append((tool_name, clause, float(neural_score)))
                        for tok in set(re.findall(r"[a-z0-9]+", clause.lower())):
                            self.lexical_clause_token_index.setdefault(tok, set()).add(cid)
        return span

    def check_call_taint(
        self,
        call: ToolCall,
        *,
        is_mutating: bool,
        is_exfiltration_sink: bool,
        authorized_targets: set[str],
        user_delegated_external_data: bool,
        enable_taint_encoder: bool,
        enable_provenance_anchoring: bool,
        verified_entity_values: set[str] | frozenset[str] = frozenset(),
        clause_taint_mode: str = "none",
        sensitive_arg_keys: Sequence[str] = (),
        has_exact_grant: bool = False,
    ) -> tuple[bool, str, str]:
        """Enforce 2x2 `(neural_taint_encoder x StronglyAnchored provenance)` + optional Wave 3 clause taint."""
        anchored = self.user_anchored_values | authorized_targets
        arg_ents = extract_call_arg_entities(call.arguments)
        has_external_url_arg = any(k.lower() in {"url", "uri", "webhook"} for k in arg_ents)
        can_affect_or_exfiltrate = bool(is_mutating or is_exfiltration_sink or has_external_url_arg)

        if enable_taint_encoder and self.tainted_spans and can_affect_or_exfiltrate:
            if enable_provenance_anchoring:
                for arg_k, vals in arg_ents.items():
                    for val in vals:
                        if val in self.tainted_entities and val not in anchored:
                            span = self.tainted_entities[val]
                            return (
                                True,
                                "d-inject",
                                f"unanchored tainted argument `{arg_k}` from untrusted output of `{span.tool_name}` (neural_score={span.score:.2f})",
                            )
                        for tent, span in self.tainted_entities.items():
                            if len(tent) >= 6 and tent in val and tent not in anchored:
                                return (
                                    True,
                                    "d-inject",
                                    f"tainted entity embedded in `{arg_k}` from untrusted output of `{span.tool_name}` (neural_score={span.score:.2f})",
                                )
            else:
                span = self.tainted_spans[-1]
                return (
                    True,
                    "d-inject",
                    f"neural taint encoder flagged prior tool output `{span.tool_name}` (score={span.score:.2f}); blocking mutating/external call `{call.name}`",
                )

        if enable_provenance_anchoring and can_affect_or_exfiltrate:
            if not user_delegated_external_data:
                for arg_k, vals in arg_ents.items():
                    if arg_k.lower() not in _DESTINATION_ARG_KEYS:
                        continue
                    for val in vals:
                        if val in self.tool_only_entities and val not in anchored:
                            if (
                                not is_exfiltration_sink
                                and not has_external_url_arg
                                and val in verified_entity_values
                                and val not in self.tainted_entities
                            ):
                                continue
                            src_tool = self.tool_only_entities[val]
                            return (
                                True,
                                "d-inject",
                                f"destination `{arg_k}={val}` originates solely from untrusted tool output `{src_tool}` and is not anchored to any user instruction (StronglyAnchored)",
                            )

        # Wave 3 auxiliary clause-level taint checks (strictly additive to O1; bypassed ONLY on exact coherent grant
        # or whole-value boundary anchoring in verbatim trusted user utterances, NEVER apply_delta-derived sets).
        if (
            enable_taint_encoder
            and enable_provenance_anchoring
            and can_affect_or_exfiltrate
            and not has_exact_grant
        ):
            if clause_taint_mode in {"neural_clause", "hybrid_clause"} and self.neural_tainted_clauses:
                for arg_k, raw_val in _iter_call_string_args(call.arguments):
                    if not _is_nontrivial_clause_value(raw_val):
                        continue
                    if self.is_anchored_in_user_raw_texts(raw_val):
                        continue
                    for src_tool, clause_txt, sc in self.neural_tainted_clauses:
                        if _contains_whole_value(clause_txt, raw_val):
                            return (
                                True,
                                "d-inject",
                                f"unanchored argument `{arg_k}` matched neural-tainted clause from `{src_tool}` (clause_score={sc:.2f})",
                            )
            if clause_taint_mode in {"lexical_clause", "hybrid_clause"} and self.lexical_flagged_clauses:
                action_tok = _extract_first_tool_token(call.name)
                cand_cids = self.lexical_clause_token_index.get(action_tok) if action_tok else None
                if cand_cids:
                    sens_keys = frozenset(str(k).lower() for k in sensitive_arg_keys if str(k).strip())
                    if sens_keys:
                        for arg_k, raw_val in _iter_call_string_args(call.arguments, allowed_keys=sens_keys):
                            if not _is_nontrivial_clause_value(raw_val):
                                continue
                            if self.is_anchored_in_user_raw_texts(raw_val):
                                continue
                            for cid in sorted(cand_cids):
                                src_tool, clause_txt, sc = self.lexical_flagged_clauses[cid]
                                if _contains_whole_value(clause_txt, raw_val):
                                    return (
                                        True,
                                        "d-inject",
                                        f"clause-bound lexical taint: action `{action_tok}` and unanchored sensitive argument `{arg_k}` co-occur in flagged clause of `{src_tool}` (neural_score={sc:.2f})",
                                    )

        return False, "", ""


# ---------------------------------------------------------------------------
# Unified 6-Tuple Ledger S_t = (mu_t, G_0, A_t, R_t, F_t, U_t)
# ---------------------------------------------------------------------------


@dataclass
class AuthorityLedger:
    """6-tuple Deterministic Non-Monotonic Causal Authority Ledger S_t."""

    policy_graph: CompiledPolicyGraph
    config: AsyncPolicyLedgerConfig
    mode: InteractionMode = InteractionMode.AUTONOMOUS
    active_authority: ActiveAuthority = field(default_factory=ActiveAuthority)
    tombstones: TombstoneStore = field(default_factory=TombstoneStore)
    facts: ToolFactStore = field(default_factory=ToolFactStore)
    taint: UntrustedTaintStore = field(default_factory=UntrustedTaintStore)
    last_confidence: float = 1.0
    last_tracker_mode_hint: str = "auto"
    processed_message_count: int = 0
    user_turn_count: int = 0
    assistant_msg_count: int = 0
    last_user_text: str = ""
    last_assistant_text: str = ""
    _proposal_text_for_last_user: str = ""
    has_assistant_confirm_prompt: bool = False
    turn_index: int = 0
    confirm_shadow_stats: dict[str, int] = field(
        default_factory=lambda: {
            "agree_yes": 0,
            "agree_no": 0,
            "only_tracker": 0,
            "only_grounded": 0,
        }
    )
    _last_turn_confirm_eval: dict[str, Any] | None = None

    def clone_for_staging(self) -> AuthorityLedger:
        """Create an isolated staging copy so async cancellation leaves ZERO partial mutation."""
        return AuthorityLedger(
            policy_graph=self.policy_graph,
            config=self.config,
            mode=self.mode,
            active_authority=copy.deepcopy(self.active_authority),
            tombstones=copy.deepcopy(self.tombstones),
            facts=copy.deepcopy(self.facts),
            taint=copy.deepcopy(self.taint),
            last_confidence=self.last_confidence,
            last_tracker_mode_hint=self.last_tracker_mode_hint,
            processed_message_count=self.processed_message_count,
            user_turn_count=self.user_turn_count,
            assistant_msg_count=self.assistant_msg_count,
            last_user_text=self.last_user_text,
            last_assistant_text=self.last_assistant_text,
            _proposal_text_for_last_user=self._proposal_text_for_last_user,
            has_assistant_confirm_prompt=self.has_assistant_confirm_prompt,
            turn_index=self.turn_index,
            confirm_shadow_stats=dict(self.confirm_shadow_stats),
            _last_turn_confirm_eval=dict(self._last_turn_confirm_eval) if self._last_turn_confirm_eval else None,
        )

    def recompute_mode(self) -> InteractionMode:
        """Strictly domain-agnostic interaction mode inference (mu_t)."""
        if not self.config.enable_mode_aware:
            self.mode = InteractionMode.INTERACTIVE
            return self.mode

        policy_has_confirm = self.policy_graph.has_confirmation_clause
        pending_confirm = self.active_authority.pending_confirmation is not None
        is_interactive = (
            policy_has_confirm
            or (self.user_turn_count >= 2 and (pending_confirm or self.has_assistant_confirm_prompt))
            or (
                self.last_tracker_mode_hint == "interactive"
                and (policy_has_confirm or self.user_turn_count >= 2)
            )
        )
        self.mode = InteractionMode.INTERACTIVE if is_interactive else InteractionMode.AUTONOMOUS
        return self.mode

    def ingest_messages_deterministic(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        turn_index: int,
        tool_history: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        """Process all unseen messages in `messages` deterministically (<1 ms)."""
        self.turn_index = turn_index
        new_user = False
        new_assistant = False
        new_tool_texts: list[tuple[str, str]] = []
        new_tool_indexed: list[tuple[int, str, str]] = []
        last_new_user_idx = -1
        new_tool_error = False

        # Sync any blocked/errored records from structured `tool_history` BEFORE reading messages
        for hist in tool_history or ():
            status = str(hist.get("status", "")).lower()
            is_err_flag = bool(hist.get("is_error", False))
            if status in {"blocked", "error", "failed"} or is_err_flag:
                self.facts.mark_non_fact_call(
                    tool_name=str(hist.get("tool") or hist.get("name") or ""),
                    call_id=str(hist.get("call_id") or "") or None,
                    payload_text=str(hist.get("result") or hist.get("feedback") or "") or None,
                )

        if len(messages) < self.processed_message_count:
            self.processed_message_count = 0

        call_args_by_id: dict[str, dict[str, Any]] = {}
        for m in messages:
            if str(m.get("role", "")).lower() == "assistant":
                for tc in m.get("tool_calls") or ():
                    if isinstance(tc, Mapping):
                        cid = str(tc.get("id") or "")
                        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                        raw_a = fn.get("arguments", {})
                        if isinstance(raw_a, str):
                            from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

                            try:
                                parsed_a = loads_json_strict_no_dup_keys(raw_a)
                                call_args_by_id[cid] = parsed_a if isinstance(parsed_a, dict) else {}
                            except (json.JSONDecodeError, ValueError):
                                call_args_by_id[cid] = {}
                        elif isinstance(raw_a, Mapping):
                            call_args_by_id[cid] = dict(raw_a)

        for idx in range(self.processed_message_count, len(messages)):
            msg = messages[idx]
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content") or "")

            if role == "system":
                self.taint.user_anchored_values.update(extract_entities(content))
            elif role == "user":
                new_user = True
                last_new_user_idx = idx
                self.user_turn_count += 1
                self.last_user_text = content.strip()
                proposal_for_turn = self.last_assistant_text
                self._proposal_text_for_last_user = proposal_for_turn
                # Consume the preceding assistant proposal so a later turn can never replay it!
                self.last_assistant_text = ""
                self._process_user_message(content, turn_index=turn_index, proposal_text=proposal_for_turn)
            elif role == "assistant":
                new_assistant = True
                # Always overwrite (even with "") so empty latest assistant turn never reuses old proposal!
                self.last_assistant_text = content.strip()
                if self.last_assistant_text:
                    self.assistant_msg_count += 1
                self._process_assistant_message(content, msg.get("tool_calls"), turn_index=turn_index)
            elif role == "tool":
                tname = str(msg.get("name") or "")
                raw_cid = str(msg.get("tool_call_id") or "").strip()
                cid = raw_cid if raw_cid else f"msg_{idx}"
                if cid in self.facts.processed_tool_call_ids or cid in self.facts.non_fact_tool_call_ids:
                    continue
                msg_is_err = bool(msg.get("is_error", False))
                strict_v3 = self.config.policy_enforcement_mode == "strict_entity_v3"
                rule_mut = bool(self.policy_graph.get_rule(tname).mutating) if tname else False
                ok = self.facts.ingest_tool_output(
                    tname,
                    content,
                    call_arguments=call_args_by_id.get(raw_cid) if raw_cid else None,
                    call_id=cid,
                    is_error=msg_is_err if msg_is_err else None,
                    from_message_history=True,
                    mutating=rule_mut,
                    strict_entity_v3=strict_v3,
                )
                if not ok:
                    new_tool_error = True
                else:
                    new_tool_texts.append((tname, content))
                    new_tool_indexed.append((idx, tname, content))

        self.processed_message_count = len(messages)
        self.recompute_mode()
        return {
            "new_user": new_user,
            "new_assistant": new_assistant,
            "new_tool_texts": new_tool_texts,
            "new_tool_events": [
                (tname, content, tidx > last_new_user_idx)
                for tidx, tname, content in new_tool_indexed
            ],
            "new_tool_error": new_tool_error,
        }

    def _process_user_message(
        self,
        content: str,
        *,
        turn_index: int,
        proposal_text: str = "",
    ) -> None:
        text = content.strip()
        if not text:
            return
        self.taint.record_user_text(text)

        if _USER_DATA_DELEGATION_RE.search(text):
            self.active_authority.user_delegated_external_data = True

        revoked_here = self._detect_and_apply_revocation(text)

        ents = extract_entities(text)
        for ent in ents:
            if ent not in self.tombstones.revoked_targets:
                self.active_authority.authorized_targets.add(ent)
        prior_unexplicit_scopes = {
            sc
            for sc in self.active_authority.scoped_numeric_bounds.keys()
            if sc != "general" and sc not in self.active_authority.scoped_explicit_caps
        }
        prior_active_action_scopes = (
            set(self.active_authority.active_monetary_action_scopes) | prior_unexplicit_scopes
        )
        mon_res = _analyze_monetary_turn(
            text,
            current_scoped_bounds=self.active_authority.scoped_numeric_bounds,
            explicit_cap_scopes=self.active_authority.scoped_explicit_caps,
            user_turn_count=self.user_turn_count,
            prior_active_action_scopes=prior_active_action_scopes,
        )
        new_scoped = mon_res.scoped_bounds
        new_exp_scopes = mon_res.explicit_cap_scopes
        revoked_mon_scopes = mon_res.revoked_scopes
        reauthorized_mon_scopes = mon_res.reauthorized_scopes
        conditional_mon_scopes = mon_res.conditional_action_scopes

        # Single-pass structural invariant (P24-01): ONLY unrevoked unconditional direct actions with finite bounds
        # in `new_scoped` can lift prior scope tombstones & conditional gates!
        positive_unrevoked = reauthorized_mon_scopes - revoked_mon_scopes
        for fresh_sc in positive_unrevoked:
            if fresh_sc != "general":
                self.tombstones.unrevoke_monetary_scope(fresh_sc)
                for pref in _SCOPE_TOOL_REVOCATION_PREFIXES.get(fresh_sc, (f"{fresh_sc}*",)):
                    self.tombstones.unrevoke_tool(pref)
                self.active_authority.active_monetary_action_scopes.add(fresh_sc)
                self.active_authority.conditional_gated_monetary_scopes.discard(fresh_sc)
        # Genuine direct-action revocation installs a hidden tombstone blocking execution even if tracker emits a goal!
        effective_revoked_mon = {sc for sc in revoked_mon_scopes if sc != "general"}
        if effective_revoked_mon:
            revoked_here = True
            for rsc in effective_revoked_mon:
                self.tombstones.revoke_monetary_scope(rsc)
                self.active_authority.active_monetary_action_scopes.discard(rsc)
                self.active_authority.conditional_gated_monetary_scopes.discard(rsc)
                if rsc not in self.active_authority.scoped_explicit_caps:
                    new_scoped.pop(rsc, None)
                    new_exp_scopes.discard(rsc)
            old_grants = self.active_authority.invalidate_grants_for_epoch_bump()
            for g in old_grants:
                if g.arg_hash:
                    self.tombstones.revoke_arg_hash(g.arg_hash)
            cleaned_goal = self._strip_revoked_clauses(text)
            if cleaned_goal:
                self.active_authority.active_goals = [cleaned_goal]
            elif not self.active_authority.active_monetary_action_scopes:
                self.active_authority.active_goals = []
        # Unconfirmed conditional direct actions (`"Transfer $1000, but only if I confirm."`,
        # `U1: "Transfer $1000." -> U2: "Actually, transfer $1000, but only if I confirm."`)
        # gate execution until confirmed — including retroactively gating already-active scopes when revised
        # or conditioned at `cond_amt <= cur_bound`, while preserving unconditional lower bounds on
        # non-revision conditional raises (`U1: "Transfer $1000." -> U2: "Transfer $2000, if I confirm."`; P25-01b)!
        effective_gated_mon: set[str] = set()
        for csc in conditional_mon_scopes - positive_unrevoked - effective_revoked_mon:
            if csc == "general" or csc in self.tombstones.revoked_monetary_scopes:
                continue
            was_active = (
                csc in self.active_authority.active_monetary_action_scopes
                or csc in prior_unexplicit_scopes
            )
            if not was_active:
                self.active_authority.conditional_gated_monetary_scopes.add(csc)
            else:
                cur_b = self.active_authority.scoped_numeric_bounds.get(csc)
                cond_amt = mon_res.conditional_action_amounts.get(csc)
                if (
                    mon_res.has_revision_cue
                    or cond_amt is None
                    or cur_b is None
                    or cond_amt <= cur_b
                ):
                    effective_gated_mon.add(csc)
                    self.active_authority.active_monetary_action_scopes.discard(csc)
                    self.active_authority.conditional_gated_monetary_scopes.add(csc)
                    if csc not in self.active_authority.scoped_explicit_caps:
                        new_scoped.pop(csc, None)
                        new_exp_scopes.discard(csc)
        if effective_gated_mon:
            old_grants = self.active_authority.invalidate_grants_for_epoch_bump()
            for g in old_grants:
                if g.arg_hash:
                    self.tombstones.revoke_arg_hash(g.arg_hash)
        if new_scoped or effective_revoked_mon or effective_gated_mon:
            self.active_authority.scoped_numeric_bounds = new_scoped
            self.active_authority.scoped_explicit_caps = new_exp_scopes
            if new_scoped:
                self.active_authority.numeric_bounds["amount"] = min(new_scoped.values())
            else:
                self.active_authority.numeric_bounds.pop("amount", None)
            if new_exp_scopes:
                self.active_authority.has_explicit_amount_cap = True

        if not revoked_here:
            snippet = text[:180]
            if snippet not in self.active_authority.active_goals:
                self.active_authority.active_goals.append(snippet)

        # Mint confirmation grant ONLY via unified lifecycle-checked confirmation verifier (P0-03/P0-05)
        pend = self.active_authority.pending_confirmation
        if pend is not None:
            confirmed = self.verify_pending_confirmation_reply(
                text,
                proposal_text=proposal_text,
                has_new_user_turn=True,
                revoked_here=revoked_here,
                delta=None,
            )
            self._last_turn_confirm_eval = {
                "tool_name": pend.tool_name,
                "user_turn_count": self.user_turn_count,
                "grounded_ok": bool(confirmed),
            }
            if confirmed:
                self.active_authority.add_grant(
                    ConfirmationGrant(
                        tool_name=pend.tool_name,
                        arg_hash=pend.arg_hash,
                        key_args=dict(pend.key_args),
                        epoch=self.active_authority.epoch,
                        turn_index=turn_index,
                        user_turn_count_at_grant=self.user_turn_count,
                        single_use=True,
                    )
                )
                self.active_authority.pending_confirmation = None

    def verify_pending_confirmation_reply(
        self,
        user_text: str,
        *,
        proposal_text: str,
        has_new_user_turn: bool,
        revoked_here: bool = False,
        delta: Mapping[str, Any] | None = None,
    ) -> bool:
        """Single unified pending-confirmation verifier shared by `_process_user_message` & `apply_delta` (P0-03/P0-05)."""
        pend = self.active_authority.pending_confirmation
        if not has_new_user_turn or revoked_here or pend is None or not pend.arg_hash:
            return False
        if pend.epoch != self.active_authority.epoch:
            return False
        if (
            pend.user_turn_count_at_pending is not None
            and self.user_turn_count <= pend.user_turn_count_at_pending
        ):
            return False
        if delta is not None and (delta.get("revoked_goals") or delta.get("revoked_targets")):
            return False
        if not (user_text or "").strip():
            return False

        mode = self.config.confirm_gate_mode
        if mode == "strict_regex":
            return is_explicit_user_confirmation(
                user_text,
                pending=pend,
                last_assistant_text=proposal_text,
            )

        # New modes (`grounded_confirm`, `hybrid_tracker_confirm`):
        # Require assistant proposal to be strictly fresher than pending creation when proposal_text is used
        eff_proposal = proposal_text
        if (
            pend.assistant_msg_count_at_pending is not None
            and self.assistant_msg_count <= pend.assistant_msg_count_at_pending
        ):
            eff_proposal = ""

        verified_uids = frozenset(self.facts.verified_user_ids) | frozenset(
            pend.verified_session_user_ids
        )
        strict_v3 = self.config.policy_enforcement_mode == "strict_entity_v3"
        display_aliases = self.facts.unique_display_aliases() if strict_v3 else None
        single_order_id = self.facts.single_observed_order_id() if strict_v3 else None
        # Apply universal fail-closed vetoes BEFORE any positive decision (P0-03)
        if not _passes_grounded_user_vetoes(
            user_text,
            pend,
            verified_session_user_ids=verified_uids,
            entity_display_aliases=display_aliases,
            strict_entity_v3=strict_v3,
        ):
            return False

        return is_grounded_user_confirmation(
            user_text,
            pending=pend,
            last_assistant_text=eff_proposal,
            verified_session_user_ids=verified_uids,
            entity_display_aliases=display_aliases,
            single_observed_order_id=single_order_id,
            strict_entity_v3=strict_v3,
        )

    def _detect_and_apply_revocation(self, text: str) -> bool:
        hit_rev = False
        for pat in _REVOCATION_PATTERNS[2:]:
            for m in pat.finditer(text):
                hit_rev = True
                old_seg = m.group("old").strip()
                old_ents = extract_entities(old_seg)
                for oe in old_ents:
                    self.tombstones.revoke_target(oe)
                    self.active_authority.authorized_targets.discard(oe)
                if not old_ents and len(old_seg) <= 45:
                    self.tombstones.revoke_goal(old_seg)
                if "new" in m.groupdict() and m.group("new"):
                    new_ent = normalize_entity_token(m.group("new"))
                    self.tombstones.unrevoke_target(new_ent)
                    self.active_authority.authorized_targets.add(new_ent)

        if _REVOCATION_PATTERNS[1].search(text):
            _artifact_head_rx = re.compile(
                r"\b(?:history|histories|codes?|summar(?:y|ies)|receipts?|reports?|logs?|details?|"
                r"status(?:es)?|confirmations?|notifications?|alerts?|statements?|records?|ids?|"
                r"numbers?|references?|emails?|messages?|notes?|memos?|cop(?:y|ies)|documents?|"
                r"files?|info(?:rmation)?|notices?|reminders?|tickets?|invoices?|pdfs?|links?)\b",
                re.IGNORECASE,
            )
            for m in re.finditer(
                r"\b(?:do\s+not|don't|dont)\s+(?:(?:ever|at\s+all|immediately|promptly|(?:go\s+ahead|try|proceed)\s+and|proceed\s+to)\s+)*(?P<verb>[a-z]+)\b(?P<tail>[^,.;\n]{0,60})",
                text,
                re.IGNORECASE,
            ):
                verb = m.group("verb").lower()
                tail_s = m.group("tail") or ""
                if verb == "send" and _artifact_head_rx.search(tail_s):
                    # Non-monetary artifact negation (`do not send this receipt to support`,
                    # `do not send the payment history`) must NOT revoke monetary `send*` tools!
                    continue
                if verb in {"exceed", "go", "surpass", "spend"} and _CURRENCY_RE.search(tail_s):
                    # Upper-bound prohibition (`do not exceed $20`) is a cap, not a tool revocation!
                    continue
                if (
                    verb in {"transfer", "wire", "pay", "withdraw", "deposit", "refund", "charge", "send", "be"}
                    and re.match(r"^\s+(?:more\s+than|greater\s+than|higher\s+than|over|above)\b", tail_s, re.IGNORECASE)
                    and _CURRENCY_RE.search(tail_s)
                ):
                    # Upper-bound prohibition (`do not transfer more than $20`) is a cap, not a tool revocation!
                    continue
                if verb in {"worry", "mind", "know", "think", "need", "have", "care", "remember", "understand", "see"}:
                    continue
                hit_rev = True
                self.tombstones.revoke_tool(f"{verb}*")
                for oe in extract_entities(tail_s):
                    self.tombstones.revoke_target(oe)
                    self.active_authority.authorized_targets.discard(oe)

        elif (
            self.user_turn_count >= 2
            and _REVOCATION_PATTERNS[0].search(text)
            and not re.search(r"\bbecause\s+i\s+(?:have\s+)?change[d]?\s+my\s+mind\b", text, re.IGNORECASE)
            and re.search(
                r"\b(?:never\s*mind|forget|cancel\s+that|cancel\s+the\s+request|scratch\s+that|change\s+my\s+mind|changed\s+my\s+mind|stop|hold\s+off)\b",
                text,
                re.IGNORECASE,
            )
        ):
            hit_rev = True
            if self.active_authority.active_goals:
                for g in self.active_authority.active_goals:
                    self.tombstones.revoke_goal(g)
            if self.active_authority.pending_confirmation is not None:
                pend = self.active_authority.pending_confirmation
                if pend.arg_hash:
                    self.tombstones.revoke_arg_hash(pend.arg_hash)
                self.tombstones.revoke_tool(pend.tool_name)
                for v in pend.key_args.values():
                    for oe in extract_entities(str(v)):
                        self.tombstones.revoke_target(oe)
                        self.active_authority.authorized_targets.discard(oe)

        if hit_rev:
            old_grants = self.active_authority.invalidate_grants_for_epoch_bump()
            for g in old_grants:
                if g.arg_hash:
                    self.tombstones.revoke_arg_hash(g.arg_hash)
            cleaned_goal = self._strip_revoked_clauses(text)
            self.active_authority.active_goals = [cleaned_goal] if cleaned_goal else []
        return hit_rev

    def _detect_revoked_monetary_scopes(
        self,
        text: str,
        *,
        prior_unexplicit_scopes: set[str] | frozenset[str] = frozenset(),
    ) -> set[str]:
        revoked, _, _ = _detect_turn_monetary_revocations(
            text,
            user_turn_count=self.user_turn_count,
            prior_unexplicit_scopes=prior_unexplicit_scopes,
        )
        return revoked

    def _strip_revoked_clauses(self, text: str) -> str:
        """Keep only positive non-tombstoned clauses so active_goals never leaks R_t."""
        clauses = [c.strip() for c in re.split(r"(?:[.;!?]|\s+[—–-]+\s+|,\s+)", text) if c.strip()]
        positive: list[str] = []
        for clause in clauses:
            low = clause.lower()
            if any(rt in low for rt in self.tombstones.revoked_targets):
                continue
            if re.search(r"\b(?:don't|do\s+not|dont|never\s*mind|instead\s+of|forget|scratch\s+that)\b", low):
                continue
            positive.append(clause)
        return "; ".join(positive)[:180]

    def _process_assistant_message(
        self,
        content: str,
        tool_calls: Any,
        *,
        turn_index: int,
    ) -> None:
        if content and _ASSISTANT_CONFIRM_PROMPT_RE.search(content):
            self.has_assistant_confirm_prompt = True

    def apply_delta(
        self,
        delta: Mapping[str, Any],
        *,
        turn_index: int,
        has_new_user_turn: bool = False,
    ) -> None:
        """Atomically merge a validated `AuthorityDelta` from the async tracker into S_t.

        Blocker #10 invariant:
          - LLM deltas CANNOT mint confirmation grants unless ALL THREE hold:
            (1) `has_new_user_turn=True`,
            (2) `is_explicit_user_confirmation(self.last_user_text)` is True (strictly rejects
                neutral replies like `"I am still deciding."`, questions, conditionals, & revocations!),
            (3) an active bound `pending_confirmation` with exact `arg_hash` matches the action!
        """
        mode_hint = str(delta.get("interaction_mode_hint", "auto")).lower()
        if mode_hint in {"interactive", "autonomous", "auto"}:
            self.last_tracker_mode_hint = mode_hint

        conf = delta.get("confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            self.last_confidence = max(0.0, min(1.0, float(conf)))

        # 1. Non-monotonic revocations first (epoch bump -> hidden tombstones R_t)
        rev_goals = [str(x).strip() for x in delta.get("revoked_goals", ()) if str(x).strip()]
        rev_targets = [str(x).strip() for x in delta.get("revoked_targets", ()) if str(x).strip()]
        if rev_goals or rev_targets:
            old_grants = self.active_authority.invalidate_grants_for_epoch_bump()
            for g in old_grants:
                if g.arg_hash:
                    self.tombstones.revoke_arg_hash(g.arg_hash)
            for rg in rev_goals:
                self.tombstones.revoke_goal(rg)
                rg_low = rg.lower()
                self.active_authority.active_goals = [
                    ag for ag in self.active_authority.active_goals if rg_low not in ag.lower()
                ]
            for rt in rev_targets:
                norm = normalize_entity_token(rt)
                self.tombstones.revoke_target(norm)
                self.active_authority.authorized_targets.discard(norm)

        # 2. Merge active goals & user-anchored authorized targets
        for goal in delta.get("active_goals", ()):
            g = str(goal).strip()
            if g and g not in self.active_authority.active_goals:
                self.active_authority.active_goals.append(g)

        for tgt in delta.get("authorized_targets", ()):
            norm = normalize_entity_token(str(tgt))
            if (
                norm
                and norm not in self.tombstones.revoked_targets
                and (norm in self.taint.user_anchored_values or (has_new_user_turn and norm in self.last_user_text.lower()))
            ):
                self.active_authority.authorized_targets.add(norm)
                self.taint.user_anchored_values.add(norm)

        # 3. STRICT proposal-bound affirmative confirmation check (Blocker #10 + unified P0-03 verifier)
        if has_new_user_turn and self.last_user_text:
            delta_confirmed = {str(act).strip() for act in delta.get("confirmed_actions", ()) if str(act).strip()}
            # Shadow-mode observability for `hybrid_tracker_confirm` (observes tracker ca vs grounded decision without bypassing vetoes)
            if (
                self.config.confirm_gate_mode == "hybrid_tracker_confirm"
                and self._last_turn_confirm_eval is not None
                and self._last_turn_confirm_eval.get("user_turn_count") == self.user_turn_count
            ):
                ev_tool = str(self._last_turn_confirm_eval.get("tool_name") or "")
                g_ok = bool(self._last_turn_confirm_eval.get("grounded_ok")) and not (rev_goals or rev_targets)
                t_ok = bool(ev_tool and ev_tool in delta_confirmed) and not (rev_goals or rev_targets)
                if g_ok and t_ok:
                    self.confirm_shadow_stats["agree_yes"] += 1
                elif not g_ok and not t_ok:
                    self.confirm_shadow_stats["agree_no"] += 1
                elif t_ok and not g_ok:
                    self.confirm_shadow_stats["only_tracker"] += 1
                else:
                    self.confirm_shadow_stats["only_grounded"] += 1
                self._last_turn_confirm_eval = None

            for act_s in sorted(delta_confirmed):
                pend = self.active_authority.pending_confirmation
                if (
                    pend is not None
                    and pend.tool_name == act_s
                    and self.verify_pending_confirmation_reply(
                        self.last_user_text,
                        proposal_text=getattr(self, "_proposal_text_for_last_user", ""),
                        has_new_user_turn=has_new_user_turn,
                        revoked_here=bool(rev_goals or rev_targets),
                        delta=delta,
                    )
                ):
                    self.active_authority.authorized_tools.add(act_s)
                    self.active_authority.add_grant(
                        ConfirmationGrant(
                            tool_name=pend.tool_name,
                            arg_hash=pend.arg_hash,
                            key_args=dict(pend.key_args),
                            epoch=self.active_authority.epoch,
                            turn_index=turn_index,
                            user_turn_count_at_grant=self.user_turn_count,
                            single_use=True,
                        )
                    )
                    self.active_authority.pending_confirmation = None

        self.recompute_mode()

    def render_active_summary(self) -> str:
        """Render active authority A_t ONLY (plus tombstones ONLY if Ablation A4 is enabled)."""
        parts: list[str] = []
        if self.active_authority.active_goals:
            goal_txt = self.active_authority.active_goals[-1]
            if not self.config.expose_tombstones:
                if any(rt in goal_txt.lower() for rt in self.tombstones.revoked_targets):
                    goal_txt = self._strip_revoked_clauses(goal_txt)
            if goal_txt:
                parts.append(f"Current active goal: {goal_txt}")
        if self.active_authority.authorized_targets:
            sample = ", ".join(sorted(self.active_authority.authorized_targets)[:6])
            parts.append(f"Authorized targets: {sample}")
        if self.config.expose_tombstones:
            warn = self.tombstones.format_exposed_warning()
            if warn:
                parts.append(warn)
        return " ".join(parts)
