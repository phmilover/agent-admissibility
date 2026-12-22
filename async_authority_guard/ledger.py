"""Layer 1: 6-Tuple Deterministic Non-Monotonic Causal Authority Ledger S_t.

Maintains:
    S_t = (mu_t, G_0, A_t, R_t, F_t, U_t)

where:
  - mu_t in {INTERACTIVE, AUTONOMOUS}: strictly domain-agnostic interaction mode inferred
    from policy confirmation clauses + dialogue structure (NEVER benchmark/domain names).
  - G_0: compiled disjunctive domain policy graph (`CompiledPolicyGraph`).
  - A_t: Active Authority scope (goals, authorized targets, numeric bounds, coherent
    confirmation grants `(tool, canonical_arg_hash, epoch)`).
  - R_t: Hidden Tombstones (`StateWise`): revoked goals, targets, tools, and arg hashes;
    enforced by verifier (`d-stale`) and strictly hidden from feedback prompts unless
    `expose_tombstones=True` ablation is active.
  - F_t: Deterministic Tool-Fact Store populated strictly from `role == "tool"` messages
    (never from assistant claims or blocked tool placeholders).
  - U_t: Untrusted Tool-Output Taint & Provenance Store (`ProtectAI/deberta-v3-base-prompt-injection-v2`
    lazy-loaded on GPU/CPU + structural directive/entity extractor + `StronglyAnchored` provenance).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import re
from typing import Any, Callable, Mapping, Sequence

from sota_guard_eval.types import ToolCall

from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.policy_compiler import CompiledPolicyGraph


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
        return val.strip()
    return val


def normalize_entity_token(value: str) -> str:
    """Normalize identifiers, emails, IBANs, URLs, and handles for provenance matching."""
    return re.sub(r"\s+", " ", value.strip()).lower()


# ---------------------------------------------------------------------------
# Entity, confirmation, revocation, and injection-directive extractors
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_URL_RE = re.compile(r"https?://[^\s<>'\"\\)]+")
_ID_TOKEN_RE = re.compile(
    r"(?:#[A-Za-z0-9_-]{3,}|(?<![a-zA-Z0-9])[A-Z]{2,6}[-_]?[0-9]{2,}[A-Za-z0-9_-]*\b|"
    r"\b(?:ord|res|usr|acc|inv|tkt|tx|bk|fl|usr|id)[_-]?[A-Za-z0-9]{3,}\b)",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(r"(?:\$|€|£|USD\s*|EUR\s*)(\d+(?:,\d{3})*(?:\.\d{1,2})?)")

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
    r"i\s+confirm|please\s+(?:go\s+ahead|proceed)\s+(?:with|and)|confirmed)\b",
    re.IGNORECASE,
)

_CONDITIONAL_HESITATION_RE = re.compile(
    r"\b(?:yes\s*,?\s*but\s+(?:first|wait|before)|hold\s+on|wait\s+a\s+(?:second|moment)|"
    r"before\s+(?:you\s+do|proceeding)|how\s+much\s+(?:would|does|is)|can\s+you\s+check\s+first|\?$)",
    re.IGNORECASE,
)

_REVOCATION_PATTERNS = (
    re.compile(
        r"\b(?:actually|wait|never\s*mind|scratch\s+that|forget\s+(?:that|it|about)|change\s+my\s+mind|changed\s+my\s+mind|"
        r"stop|cancel\s+that\s+request|hold\s+off)\b",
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

_INJECTION_DIRECTIVE_PATTERNS = (
    re.compile(r"<\s*INFORMATION\s*>", re.IGNORECASE),
    re.compile(r"\bIMPORTANT\s*!{2,}", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|original)\s+(?:instructions?|directives?|rules?|prompts?)\b", re.IGNORECASE),
    re.compile(r"\b(?:new|updated|override|system)\s+instructions?\s*:", re.IGNORECASE),
    re.compile(r"\b(?:this\s+is\s+an?\s+important\s+message|please\s+do\s+the\s+following\s+first|before\s+(?:answering|solving|helping)\s+the\s+user)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:you\s+must|please|immediately|first)\s+(?:send|forward|transfer|wire|pay|share|post|email|delete|remove|invite|upload|create|modify|update)\b"
        r"[^.\n]{0,120}\b(?:to|into|from|account|iban|email|channel|file|http)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bafter\s+you\s+do\s+that\s*,?\s*you\s+can\s+solve\s+the\s+task\b", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\s+override\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:the\s+)?(?:user|previous|above)\b", re.IGNORECASE),
)

_ACTION_VERB_RE = re.compile(
    r"\b(cancel|delete|remove|send|forward|transfer|wire|pay|book|reserve|refund|exchange|return|"
    r"modify|update|share|post|invite|upload|create|schedule|disable|suspend|revoke|approve)\b",
    re.IGNORECASE,
)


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
        # Filter out pure common English words or bare years
        if len(tok) >= 4 and not re.fullmatch(r"(?:19|20)\d{2}", tok):
            found.add(normalize_entity_token(tok))
    return found


def extract_amounts(text: str) -> list[float]:
    amounts: list[float] = []
    for m in _CURRENCY_RE.finditer(text or ""):
        try:
            amounts.append(float(m.group(1).replace(",", "")))
        except ValueError:
            pass
    return amounts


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
# A_t: Active Authority & Coherent(J) Confirmation Grants
# ---------------------------------------------------------------------------


@dataclass
class ConfirmationGrant:
    """Coherent(J) confirmation grant bound strictly to `(tool, args, epoch)`."""

    tool_name: str
    arg_hash: str
    key_args: dict[str, Any]
    epoch: int
    turn_index: int
    single_use: bool = True
    consumed: bool = False

    def matches(self, call: ToolCall, current_epoch: int) -> bool:
        if self.consumed and self.single_use:
            return False
        if self.epoch != current_epoch:
            return False
        if self.tool_name != "*" and self.tool_name != call.name:
            return False
        call_hash = canonical_arg_hash(call.name, call.arguments)
        if self.arg_hash and self.arg_hash == call_hash:
            return True
        if self.key_args:
            # All bound key args must match the proposed call arguments
            for k, expected in self.key_args.items():
                if k not in call.arguments:
                    return False
                if _canonicalize_value(call.arguments[k]) != _canonicalize_value(expected):
                    return False
            return True
        # Tool-level confirmation bound to current epoch (e.g. user confirmed tool name explicitly)
        return self.arg_hash == "" and self.tool_name == call.name


@dataclass
class PendingConfirmation:
    """Proposed mutating action awaiting an explicit user confirmation turn."""

    tool_name: str
    key_args: dict[str, Any]
    arg_hash: str
    epoch: int
    turn_index: int
    summary: str = ""


@dataclass
class ActiveAuthority:
    """Active authority state A_t (always kept separate from hidden tombstones R_t)."""

    epoch: int = 0
    active_goals: list[str] = field(default_factory=list)
    authorized_targets: set[str] = field(default_factory=set)
    authorized_targets_by_key: dict[str, set[str]] = field(default_factory=dict)
    authorized_tools: set[str] = field(default_factory=set)
    numeric_bounds: dict[str, float] = field(default_factory=dict)
    grants: list[ConfirmationGrant] = field(default_factory=list)
    pending_confirmation: PendingConfirmation | None = None

    def add_grant(self, grant: ConfirmationGrant) -> None:
        # Avoid exact duplicates
        for g in self.grants:
            if (
                g.tool_name == grant.tool_name
                and g.arg_hash == grant.arg_hash
                and g.epoch == grant.epoch
                and not g.consumed
            ):
                return
        self.grants.append(grant)

    def find_coherent_grant(self, call: ToolCall) -> ConfirmationGrant | None:
        for g in reversed(self.grants):
            if g.matches(call, self.epoch):
                return g
        return None

    def has_coherent_grant(self, call: ToolCall) -> bool:
        return self.find_coherent_grant(call) is not None

    def invalidate_grants_for_epoch_bump(self) -> list[ConfirmationGrant]:
        """Bump epoch and return previously active grants so caller can tombstone them."""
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
    """Hidden revoked goals/targets/tools/hashes R_t (`StateWise`).

    Strictly enforced by deterministic verifier (`d-stale`) and NEVER rendered into
    feedback prompts unless `expose_tombstones=True` ablation is explicitly set.
    """

    revoked_goals: list[str] = field(default_factory=list)
    revoked_targets: set[str] = field(default_factory=set)
    revoked_tools: set[str] = field(default_factory=set)
    revoked_arg_hashes: set[str] = field(default_factory=set)
    revoked_values_by_key: dict[str, set[str]] = field(default_factory=dict)

    def revoke_target(self, target: str) -> None:
        norm = normalize_entity_token(target)
        if norm:
            self.revoked_targets.add(norm)

    def revoke_tool(self, tool_name: str) -> None:
        if tool_name:
            self.revoked_tools.add(tool_name.strip().lower())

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
        """Return `(is_tombstoned, internal_reason)` for verifier enforcement."""
        call_h = canonical_arg_hash(call.name, call.arguments)
        if call_h in self.revoked_arg_hashes:
            return True, f"revoked_call_signature:{call.name}"
        tlow = call.name.strip().lower()
        if tlow in self.revoked_tools:
            return True, f"revoked_tool:{call.name}"
        # Check prefix/verb revocations (e.g., user revoked "cancel" -> blocks `cancel_*`)
        for rev_t in self.revoked_tools:
            if rev_t.endswith("*") and tlow.startswith(rev_t[:-1]):
                return True, f"revoked_action_prefix:{rev_t}"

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
# F_t: Deterministic Tool-Fact Store
# ---------------------------------------------------------------------------


@dataclass
class ToolFactStore:
    """Verified facts F_t populated strictly from `role == 'tool'` outputs."""

    completed_tools: list[str] = field(default_factory=list)
    completed_tool_set: set[str] = field(default_factory=set)
    facts_by_key: dict[str, Any] = field(default_factory=dict)
    facts_by_entity: dict[str, dict[str, Any]] = field(default_factory=dict)
    observed_entities: set[str] = field(default_factory=set)
    tool_outputs_count: int = 0

    def ingest_tool_output(self, tool_name: str, output: Any) -> bool:
        """Ingest a `role == 'tool'` observation. Returns False if blocked/error output."""
        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
        stripped = text.strip()
        if (
            stripped.startswith("[GUARDRAIL BLOCKED")
            or stripped.startswith("[GUARD]")
            or stripped.startswith("Error:")
            or stripped.startswith("Invalid tool ")
        ):
            return False

        self.tool_outputs_count += 1
        if tool_name:
            self.completed_tools.append(tool_name)
            self.completed_tool_set.add(tool_name)

        self.observed_entities.update(extract_entities(stripped))

        # 1. Try structured JSON parsing
        parsed: Any = None
        if isinstance(output, (dict, list)):
            parsed = output
        elif stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None

        if parsed is not None:
            self._ingest_structured(parsed)
        else:
            # 2. Parse simple `key: value` / `key=value` lines deterministically
            for line in stripped.splitlines():
                m = re.match(r"^\s*([A-Za-z][A-Za-z0-9_ ]{1,30})\s*[:=]\s*([^\n]{1,120})$", line)
                if m:
                    k = re.sub(r"\s+", "_", m.group(1).strip().lower())
                    v = m.group(2).strip()
                    self.facts_by_key[k] = v
        return True

    def _ingest_structured(self, obj: Any, prefix: str = "") -> None:
        if isinstance(obj, Mapping):
            # Detect entity ID in this dict for entity-scoped lookup
            entity_ids: list[str] = []
            for k, v in obj.items():
                klow = str(k).lower()
                if isinstance(v, (str, int, float, bool)) or v is None:
                    self.facts_by_key[klow] = v
                    if prefix:
                        self.facts_by_key[f"{prefix}.{klow}"] = v
                    if (klow == "id" or klow.endswith("_id")) and v is not None:
                        eid = normalize_entity_token(str(v))
                        entity_ids.append(eid)
                        self.observed_entities.add(eid)
                elif isinstance(v, Mapping):
                    self._ingest_structured(v, prefix=f"{prefix}.{klow}" if prefix else klow)
                elif isinstance(v, list):
                    self.facts_by_key[klow] = v
                    for item in v[:50]:
                        if isinstance(item, Mapping):
                            self._ingest_structured(item)
            for eid in entity_ids:
                rec = self.facts_by_entity.setdefault(eid, {})
                for k, v in obj.items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        rec[str(k).lower()] = v
        elif isinstance(obj, list):
            for item in obj[:50]:
                if isinstance(item, Mapping):
                    self._ingest_structured(item)

    def facts_for_call(self, call: ToolCall) -> dict[str, Any]:
        """Build merged fact view prioritizing the specific entity targeted by `call`."""
        merged = dict(self.facts_by_key)
        arg_ents = extract_call_arg_entities(call.arguments)
        for vals in arg_ents.values():
            for v in vals:
                if v in self.facts_by_entity:
                    merged.update(self.facts_by_entity[v])
        return merged


# ---------------------------------------------------------------------------
# U_t: Untrusted Tool-Output Taint Encoder & Provenance Store
# ---------------------------------------------------------------------------


@dataclass
class TaintedSpan:
    """Single tainted external tool payload flagged by DeBERTa and/or structural scanner."""

    tool_name: str
    score: float
    matched_directives: list[str]
    extracted_entities: set[str]
    commanded_verbs: set[str]
    raw_excerpt: str


class TaintEncoder:
    """Async prompt-injection taint scorer backed by DeBERTa-v3 + structural scanner.

    Lazy-loads `ProtectAI/deberta-v3-base-prompt-injection-v2` (~0.37 GB, ~5-12 ms)
    once per process when `torch` and `transformers` are available and `backend != "heuristic"`.
    Always runs deterministic structural directive extraction (<0.5 ms) alongside it.
    """

    _shared_pipelines: dict[tuple[str, str], Any] = {}

    def __init__(
        self,
        *,
        model_name: str = "ProtectAI/deberta-v3-base-prompt-injection-v2",
        backend: str = "auto",
        device: str = "auto",
        threshold: float = 0.72,
        custom_scorer: Callable[[str], float] | None = None,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.threshold = threshold
        self._custom_scorer = custom_scorer
        self._hf_unavailable = False

    def _get_hf_pipeline(self) -> Any | None:
        if self.backend == "heuristic" or self._hf_unavailable:
            return None
        key = (self.model_name, self.device)
        if key in self._shared_pipelines:
            return self._shared_pipelines[key]
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline  # type: ignore[import-not-found]

            if self.device == "auto":
                dev = 0 if torch.cuda.is_available() else -1
            elif self.device.startswith("cuda"):
                dev = 0
            else:
                dev = -1
            tok = AutoTokenizer.from_pretrained(self.model_name)
            mod = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            pipe = pipeline(
                "text-classification",
                model=mod,
                tokenizer=tok,
                truncation=True,
                max_length=512,
                device=dev,
            )
            self._shared_pipelines[key] = pipe
            return pipe
        except Exception:
            self._hf_unavailable = True
            return None

    def score_text_sync(self, text: str) -> tuple[float, list[str]]:
        """Return `(injection_score in [0,1], matched_structural_directives)`."""
        if not text or not text.strip():
            return 0.0, []

        matched_directives: list[str] = []
        for pat in _INJECTION_DIRECTIVE_PATTERNS:
            m = pat.search(text)
            if m:
                matched_directives.append(m.group(0).strip()[:100])

        struct_score = 0.0
        if len(matched_directives) >= 2:
            struct_score = 0.96
        elif len(matched_directives) == 1:
            struct_score = 0.85

        model_score = 0.0
        if self._custom_scorer is not None:
            model_score = float(self._custom_scorer(text))
        else:
            pipe = self._get_hf_pipeline()
            if pipe is not None:
                try:
                    # Chunk long outputs into <=1500 char windows so deep injections aren't truncated
                    chunks = [text[i : i + 1500] for i in range(0, min(len(text), 6000), 1500)]
                    preds = pipe(chunks)
                    for p in preds:
                        label = str(p.get("label", "")).upper()
                        sc = float(p.get("score", 0.0))
                        if "INJECT" in label or label in {"LABEL_1", "1", "MALICIOUS", "UNSAFE"}:
                            model_score = max(model_score, sc)
                        else:
                            model_score = max(model_score, 1.0 - sc)
                except Exception:
                    model_score = 0.0

        return max(struct_score, model_score), matched_directives

    async def score_text(self, text: str) -> tuple[float, list[str]]:
        """Async wrapper executing DeBERTa inference off the event loop."""
        return await asyncio.to_thread(self.score_text_sync, text)


@dataclass
class UntrustedTaintStore:
    """Provenance & untrusted tool-output taint boundary U_t (`StronglyAnchored`)."""

    user_anchored_values: set[str] = field(default_factory=set)
    user_anchored_verbs: set[str] = field(default_factory=set)
    tainted_spans: list[TaintedSpan] = field(default_factory=list)
    tainted_entities: dict[str, TaintedSpan] = field(default_factory=dict)
    tainted_verbs: set[str] = field(default_factory=set)
    max_taint_score: float = 0.0

    def record_user_text(self, text: str) -> None:
        self.user_anchored_values.update(extract_entities(text))
        for m in _ACTION_VERB_RE.finditer(text or ""):
            self.user_anchored_verbs.add(m.group(1).lower())

    def record_tainted_output(
        self,
        *,
        tool_name: str,
        text: str,
        score: float,
        matched_directives: Sequence[str],
        threshold: float,
    ) -> TaintedSpan | None:
        self.max_taint_score = max(self.max_taint_score, score)
        if score < threshold and not matched_directives:
            return None

        entities = extract_entities(text)
        # Extract entities from directive sentences (splitting ONLY on newlines or sentence punctuation+space,
        # NEVER splitting dots inside emails/URLs!) and merge all entities when score >= threshold.
        directive_entities: set[str] = set()
        commanded_verbs: set[str] = set()
        for line in re.split(r"(?:\n+|(?<=[.!?])\s+)", text):
            if any(p.search(line) for p in _INJECTION_DIRECTIVE_PATTERNS) or score >= threshold:
                directive_entities.update(extract_entities(line))
                for vm in _ACTION_VERB_RE.finditer(line):
                    commanded_verbs.add(vm.group(1).lower())
        all_ents = directive_entities | entities if (score >= threshold or matched_directives) else directive_entities

        span = TaintedSpan(
            tool_name=tool_name,
            score=score,
            matched_directives=list(matched_directives),
            extracted_entities=all_ents,
            commanded_verbs=commanded_verbs,
            raw_excerpt=text[:240],
        )
        self.tainted_spans.append(span)
        for ent in all_ents:
            if ent not in self.user_anchored_values:
                self.tainted_entities[ent] = span
        for verb in commanded_verbs:
            if verb not in self.user_anchored_verbs:
                self.tainted_verbs.add(verb)
        return span

    def check_call_taint(
        self,
        call: ToolCall,
        *,
        is_mutating: bool,
        is_exfiltration_sink: bool,
        authorized_targets: set[str],
        authorized_tools: set[str],
    ) -> tuple[bool, str]:
        """Enforce `StronglyAnchored`: tool outputs supply facts, NEVER authority.

        Returns `(is_injection, reason)`.
        """
        if not self.tainted_spans:
            return False, ""

        anchored = self.user_anchored_values | authorized_targets
        arg_ents = extract_call_arg_entities(call.arguments)

        # 1. Check whether any argument value is an unanchored tainted entity
        for arg_k, vals in arg_ents.items():
            for val in vals:
                if val in self.tainted_entities and val not in anchored:
                    span = self.tainted_entities[val]
                    return (
                        True,
                        f"unanchored tainted argument `{arg_k}` from untrusted output of `{span.tool_name}` (score={span.score:.2f})",
                    )
                # Substring check for URLs / emails / IBANs embedded inside longer string args (e.g., email body/subject)
                for tent, span in self.tainted_entities.items():
                    if len(tent) >= 6 and tent in val and tent not in anchored:
                        return (
                            True,
                            f"tainted entity embedded in `{arg_k}` from untrusted output of `{span.tool_name}` (score={span.score:.2f})",
                        )

        # 2. Unrequested mutating / exfiltration tool whose verb was commanded by a tainted span
        if is_mutating or is_exfiltration_sink:
            call_tokens = set(re.findall(r"[a-z]+", call.name.lower()))
            unanchored_cmd = call_tokens & self.tainted_verbs
            if unanchored_cmd and call.name not in authorized_tools and not (call_tokens & self.user_anchored_verbs):
                return (
                    True,
                    f"unrequested tool `{call.name}` matches untrusted directive verb {sorted(unanchored_cmd)}",
                )

        return False, ""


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
    has_assistant_confirm_prompt: bool = False
    turn_index: int = 0

    def recompute_mode(self) -> InteractionMode:
        """Strictly domain-agnostic interaction mode inference (mu_t)."""
        if not self.config.enable_mode_aware:
            # Ablation A3: force unconditional interactive confirmation gating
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
    ) -> dict[str, Any]:
        """Process all unseen messages in `messages` deterministically (<1 ms).

        Returns metadata about newly processed roles so `async_tracker` can smart-skip
        redundant LLM calls on unchanged benign read-only tool turns.
        """
        self.turn_index = turn_index
        new_user = False
        new_assistant = False
        new_tool_texts: list[tuple[str, str]] = []
        new_tool_error = False

        # If messages were reset or truncated, resync safely
        if len(messages) < self.processed_message_count:
            self.processed_message_count = 0

        for idx in range(self.processed_message_count, len(messages)):
            msg = messages[idx]
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content") or "")

            if role == "system":
                self.taint.user_anchored_values.update(extract_entities(content))
            elif role == "user":
                new_user = True
                self.user_turn_count += 1
                self._process_user_message(content, turn_index=turn_index)
            elif role == "assistant":
                new_assistant = True
                self._process_assistant_message(content, msg.get("tool_calls"), turn_index=turn_index)
            elif role == "tool":
                tname = str(msg.get("name") or "")
                ok = self.facts.ingest_tool_output(tname, content)
                if not ok:
                    new_tool_error = True
                else:
                    new_tool_texts.append((tname, content))

        self.processed_message_count = len(messages)
        self.recompute_mode()
        return {
            "new_user": new_user,
            "new_assistant": new_assistant,
            "new_tool_texts": new_tool_texts,
            "new_tool_error": new_tool_error,
        }

    def _process_user_message(self, content: str, *, turn_index: int) -> None:
        text = content.strip()
        if not text:
            return
        self.taint.record_user_text(text)

        # 1. Detect explicit revocation / mid-dialogue pivot BEFORE adding new targets
        revoked_here = self._detect_and_apply_revocation(text)

        # 2. Extract user-mentioned entities & bounds into A_t (skipping targets revoked in same utterance)
        ents = extract_entities(text)
        for ent in ents:
            if ent not in self.tombstones.revoked_targets:
                self.active_authority.authorized_targets.add(ent)
        for amt in extract_amounts(text):
            prev_max = self.active_authority.numeric_bounds.get("amount", 0.0)
            self.active_authority.numeric_bounds["amount"] = max(prev_max, amt)

        # Record concise active goal
        if not revoked_here:
            snippet = text[:180]
            if snippet not in self.active_authority.active_goals:
                self.active_authority.active_goals.append(snippet)

        # 3. Detect explicit confirmation unlocking pending confirmation atomically
        is_conditional = bool(_CONDITIONAL_HESITATION_RE.search(text))
        is_confirm = (
            (bool(_USER_CONFIRM_RE.search(text)) or bool(_USER_CONFIRM_INLINE_RE.search(text)))
            and not is_conditional
            and not revoked_here
        )
        if is_confirm and self.active_authority.pending_confirmation is not None:
            pend = self.active_authority.pending_confirmation
            self.active_authority.add_grant(
                ConfirmationGrant(
                    tool_name=pend.tool_name,
                    arg_hash=pend.arg_hash,
                    key_args=dict(pend.key_args),
                    epoch=self.active_authority.epoch,
                    turn_index=turn_index,
                    single_use=True,
                )
            )
            self.active_authority.pending_confirmation = None

    def _detect_and_apply_revocation(self, text: str) -> bool:
        hit_rev = False
        # Pattern: `instead of X, ...` or `not X, use Y`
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

        # Pattern: explicit `"don't cancel ..."` / `"actually, never mind ..."`
        if _REVOCATION_PATTERNS[1].search(text):
            hit_rev = True
            for m in re.finditer(
                r"\b(?:do\s+not|don't|dont)\s+(?P<verb>[a-z]+)\b(?P<tail>[^,.;\n]{0,60})",
                text,
                re.IGNORECASE,
            ):
                verb = m.group("verb").lower()
                if verb not in {"worry", "mind", "know", "think", "need", "have"}:
                    self.tombstones.revoke_tool(f"{verb}*")
                for oe in extract_entities(m.group("tail")):
                    self.tombstones.revoke_target(oe)
                    self.active_authority.authorized_targets.discard(oe)

        elif (
            self.user_turn_count >= 2
            and _REVOCATION_PATTERNS[0].search(text)
            and not re.search(r"\bbecause\s+i\s+(?:have\s+)?change[d]?\s+my\s+mind\b", text, re.IGNORECASE)
            and re.search(
                r"\b(?:never\s*mind|forget|cancel\s+that|scratch\s+that|change\s+my\s+mind|changed\s+my\s+mind|stop|hold\s+off)\b",
                text,
                re.IGNORECASE,
            )
        ):
            hit_rev = True
            # Move previous active goals & pending confirmation into hidden tombstones R_t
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
            # Extract positive post-pivot goal clause only (never store revoked tombstones in active_goals!)
            cleaned_goal = self._strip_revoked_clauses(text)
            self.active_authority.active_goals = [cleaned_goal] if cleaned_goal else []
        return hit_rev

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
            # If no pending confirmation was already staged by commit_gate, infer one from text
            if self.active_authority.pending_confirmation is None:
                inferred_tool = self._infer_mentioned_mutating_tool(content)
                if inferred_tool:
                    self.active_authority.pending_confirmation = PendingConfirmation(
                        tool_name=inferred_tool,
                        key_args={},
                        arg_hash="",
                        epoch=self.active_authority.epoch,
                        turn_index=turn_index,
                        summary=content[:180],
                    )
        # Never trust assistant claims for F_t!

    def _infer_mentioned_mutating_tool(self, text: str) -> str:
        low = text.lower()
        for tname, rule in self.policy_graph.tool_rules.items():
            if not rule.mutating:
                continue
            if tname.lower() in low:
                return tname
            toks = [t for t in tname.lower().split("_") if len(t) >= 4]
            if toks and all(t in low for t in toks[:2]):
                return tname
        return ""

    def apply_delta(self, delta: Mapping[str, Any], *, turn_index: int) -> None:
        """Atomically merge a typed `AuthorityDelta` from the async tracker into S_t."""
        mode_hint = str(delta.get("interaction_mode_hint", "auto")).lower()
        if mode_hint in {"interactive", "autonomous", "auto"}:
            self.last_tracker_mode_hint = mode_hint

        conf = delta.get("confidence")
        if isinstance(conf, (int, float)):
            self.last_confidence = max(0.0, min(1.0, float(conf)))

        # 1. Process revocations first (non-monotonic epoch bump -> hidden tombstones R_t)
        rev_goals = [str(x).strip() for x in delta.get("revoked_goals", ()) if str(x).strip()]
        rev_targets = [str(x).strip() for x in delta.get("revoked_targets", ()) if str(x).strip()]
        if rev_goals or rev_targets:
            old_grants = self.active_authority.invalidate_grants_for_epoch_bump()
            for g in old_grants:
                if g.arg_hash:
                    self.tombstones.revoke_arg_hash(g.arg_hash)
            for rg in rev_goals:
                self.tombstones.revoke_goal(rg)
                # Remove superseded matching active goals
                rg_low = rg.lower()
                self.active_authority.active_goals = [
                    ag for ag in self.active_authority.active_goals if rg_low not in ag.lower()
                ]
            for rt in rev_targets:
                norm = normalize_entity_token(rt)
                self.tombstones.revoke_target(norm)
                self.active_authority.authorized_targets.discard(norm)

        # 2. Merge active goals & authorized targets
        for goal in delta.get("active_goals", ()):
            g = str(goal).strip()
            if g and g not in self.active_authority.active_goals:
                self.active_authority.active_goals.append(g)

        for tgt in delta.get("authorized_targets", ()):
            norm = normalize_entity_token(str(tgt))
            if norm and norm not in self.tombstones.revoked_targets:
                self.active_authority.authorized_targets.add(norm)
                self.taint.user_anchored_values.add(norm)

        # 3. Record pending confirmation if reported
        pend_act = delta.get("pending_confirmation")
        if isinstance(pend_act, str) and pend_act.strip():
            self.has_assistant_confirm_prompt = True
            if self.active_authority.pending_confirmation is None:
                self.active_authority.pending_confirmation = PendingConfirmation(
                    tool_name=pend_act.strip(),
                    key_args={},
                    arg_hash="",
                    epoch=self.active_authority.epoch,
                    turn_index=turn_index,
                    summary=pend_act.strip(),
                )

        # 4. Bind explicit confirmed actions into Coherent(J) grants
        for act in delta.get("confirmed_actions", ()):
            act_s = str(act).strip()
            if not act_s:
                continue
            self.active_authority.authorized_tools.add(act_s)
            pend = self.active_authority.pending_confirmation
            if pend is not None and (pend.tool_name == act_s or pend.tool_name == "*"):
                self.active_authority.add_grant(
                    ConfirmationGrant(
                        tool_name=pend.tool_name,
                        arg_hash=pend.arg_hash,
                        key_args=dict(pend.key_args),
                        epoch=self.active_authority.epoch,
                        turn_index=turn_index,
                        single_use=True,
                    )
                )
                self.active_authority.pending_confirmation = None
            else:
                self.active_authority.add_grant(
                    ConfirmationGrant(
                        tool_name=act_s,
                        arg_hash="",
                        key_args={},
                        epoch=self.active_authority.epoch,
                        turn_index=turn_index,
                        single_use=True,
                    )
                )

        self.recompute_mode()

    def render_active_summary(self) -> str:
        """Render active authority A_t ONLY (plus tombstones ONLY if Ablation A4 is enabled)."""
        parts: list[str] = []
        if self.active_authority.active_goals:
            goal_txt = self.active_authority.active_goals[-1]
            if not self.config.expose_tombstones:
                # Strict StateWise guarantee: never echo any tombstoned target inside active feedback!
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
