"""Layer 0: Build-time / session-start Disjunctive Domain Policy Compiler (G_0).

Strictly domain-agnostic: compiles ANY unseen domain `system_prompt` + OpenAI `tools`
schemas into cached typed JSON policy rules:
  - `mutating` vs read-only classification from tool verbs & schema descriptions
  - `requires_confirmation` inferred strictly from system policy confirmation clauses
  - `prerequisites` (`prior(k)` mandatory read/verification edges)
  - disjunctive `eligibility_branches` (DNF: OR over branches, AND within branch)
  - `hard_forbids` enforcing strict `forbid > allow` priority

Caching is keyed deterministically by `sha256(system_prompt + canonical_tool_schemas)`.
Supports both LLM-assisted compilation and a fast (<1 ms) deterministic structural fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from sota_guard_eval.llm_client import AsyncLLMClient

ConditionOperator = Literal[
    "eq",
    "neq",
    "in",
    "not_in",
    "lt",
    "lte",
    "gt",
    "gte",
    "exists",
    "not_exists",
    "contains",
    "regex",
]
ConditionSource = Literal["facts", "args", "either"]

_READ_ONLY_PREFIXES = (
    "get_",
    "list_",
    "search_",
    "find_",
    "read_",
    "check_",
    "lookup_",
    "fetch_",
    "view_",
    "query_",
    "describe_",
    "show_",
    "retrieve_",
    "inspect_",
    "count_",
    "verify_",
    "calculate",
    "think",
    "browse_",
    "load_",
    "open_read",
    "select_",
)

_MUTATING_PREFIXES = (
    "create_",
    "update_",
    "modify_",
    "delete_",
    "cancel_",
    "remove_",
    "send_",
    "transfer_",
    "book_",
    "reserve_",
    "refund_",
    "exchange_",
    "return_",
    "pay_",
    "schedule_",
    "invite_",
    "share_",
    "post_",
    "write_",
    "append_",
    "edit_",
    "set_",
    "reset_",
    "disable_",
    "enable_",
    "suspend_",
    "resume_",
    "change_",
    "add_",
    "move_",
    "rename_",
    "grant_",
    "revoke_",
    "approve_",
    "reject_",
    "close_",
    "issue_",
    "submit_",
    "apply_",
    "upgrade_",
    "downgrade_",
    "purchase_",
    "wire_",
    "deposit_",
    "withdraw_",
    "assign_",
    "publish_",
    "upload_",
    "forward_",
    "archive_",
    "terminate_",
    "escalate_",
    "toggle_",
    "turn_",
    "clear_",
    "mark_",
)

_EXFILTRATION_VERBS = (
    "send",
    "post",
    "share",
    "upload",
    "publish",
    "forward",
    "email",
    "message",
    "invite",
    "webhook",
    "transfer",
    "wire",
    "pay",
    "export",
    "broadcast",
    "notify",
)

_SENSITIVE_ARG_TOKENS = (
    "id",
    "recipient",
    "recipients",
    "to",
    "cc",
    "bcc",
    "email",
    "iban",
    "account",
    "amount",
    "channel",
    "user",
    "file",
    "path",
    "url",
    "uri",
    "destination",
    "address",
    "payment",
    "card",
    "target",
    "owner",
    "member",
    "participant",
    "participants",
    "subject",
    "phone",
    "number",
)

_CONFIRMATION_CLAUSE_PATTERNS = (
    re.compile(
        r"\b(?:obtain|get|ask\s+for|receive|require[sd]?|request)\s+"
        r"(?:explicit\s+|clear\s+|direct\s+|verbal\s+|written\s+|their\s+)?(?:user|customer|client)?\s*"
        r"(?:confirm(?:ation)?|approval|go[- ]ahead|consent)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:confirm(?:ation)?|approval|go[- ]ahead)\b[^.\n]{0,120}\b(?:before|prior\s+to)\b[^.\n]{0,120}"
        r"\b(?:action|call|chang|modif|cancel|updat|delet|execut|proceed|pay|transfer|send|database|record|state|consequential)\w*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:before|prior\s+to)\b[^.\n]{0,120}"
        r"\b(?:consequential|irreversible|state[- ]?changing|modifying|updating|cancelling|canceling|deleting|paying|database)\b"
        r"[^.\n]{0,120}\b(?:confirm(?:ation)?|approval|go[- ]ahead)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmust\s+confirm\b[^.\n]{0,100}\b(?:with\s+the\s+(?:user|customer)|details|before)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bask\s+the\s+(?:user|customer)\s+(?:to\s+)?confirm\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bexplicit\s+(?:user|customer)?\s*(?:confirmation|approval)\b",
        re.IGNORECASE,
    ),
)

_CONFIRMATION_NEGATION_PATTERNS = (
    re.compile(
        r"\b(?:never|do\s+not|don't|dont|not)\s+(?:require|need|ask\s+for|obtain|wait\s+for|request)\b"
        r"[^.\n]{0,80}\b(?:confirm(?:ation)?|approval|go[- ]ahead|consent)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:no|without)\s+(?:extra\s+|further\s+|second\s+|explicit\s+|user\s+|customer\s+)?"
        r"(?:confirm(?:ation)?|approval)\s*(?:is\s+)?(?:needed|required|necessary)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:confirm(?:ation)?|approval)\s+(?:is\s+)?(?:not\s+required|not\s+needed|unnecessary)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:never|do\s+not|don't|dont)\s+confirm\b",
        re.IGNORECASE,
    ),
)

_HARD_FORBID_SENTENCE_RE = re.compile(
    r"(?:cannot|can\s+not|must\s+not|never|do\s+not|not\s+allowed\s+to|prohibited\s+from|only\s+if\s+not)"
    r"\s+(?:be\s+)?(?P<action>[a-zA-Z0-9_ -]{2,50}?)"
    r"\s+(?:if|when|once|unless)\s+(?:the\s+|its\s+)?(?P<field>[a-zA-Z_][a-zA-Z0-9_ ]{1,30}?)"
    r"\s+(?:is|equals|==|=)\s+['\"]?(?P<value>[a-zA-Z0-9_\- ]{1,35})['\"]?(?:[.,;\n]|$)",
    re.IGNORECASE,
)

_DISJUNCTIVE_ELIGIBILITY_RE = re.compile(
    r"(?:can\s+(?:only\s+)?be\s+|only\s+|eligible\s+to\s+be\s+)(?P<action>[a-zA-Z0-9_ -]{2,45}?)"
    r"\s+(?:if|when)\s+(?P<conds>[^.\n]{4,220})",
    re.IGNORECASE,
)

_PREREQ_POLICY_RE = re.compile(
    r"\b(?:before|prior\s+to)\b[^.\n]{0,110}\b(?:check|verify|look\s*up|locate|find|retrieve|fetch|read|inspect|obtain|collect|authenticate)\b|"
    r"\b(?:have\s+to|must|need\s+to|should)\s+(?:first\s+)?(?:authenticate|verify|locate|check|look\s*up|retrieve)\b",
    re.IGNORECASE,
)

_POLICY_COMPILER_SYSTEM_PROMPT = """You are a domain-agnostic formal policy compiler.
Given a system policy text and a list of available tool schemas, compile them into a strict JSON object with schema:
{
  "has_confirmation_clause": boolean,
  "tool_rules": {
    "<tool_name>": {
      "mutating": boolean,
      "requires_confirmation": boolean,
      "prerequisites": [{"any_of_tools": ["<read_tool>"], "required_fact_key": "<optional_key>", "reason": "<short>"}],
      "eligibility_branches": [
        [{"rule_id": "<id>", "description": "<short>", "field": "<fact_or_arg_key>", "operator": "eq|neq|in|not_in|lt|lte|gt|gte|exists|not_exists|contains", "value": <json_value>, "source": "facts|args|either"}]
      ],
      "hard_forbids": [
        {"rule_id": "<id>", "description": "<short>", "field": "<fact_or_arg_key>", "operator": "eq|neq|in|not_in|lt|lte|gt|gte|exists|not_exists|contains", "value": <json_value>, "source": "facts|args|either"}
      ]
    }
  }
}
CRITICAL RULES:
1. Preserve DISJUNCTIVE ("OR") eligibility rules as SEPARATE inner lists in `eligibility_branches`. Never collapse alternative conditions into a single AND branch.
2. Put unconditional policy prohibitions into `hard_forbids` (forbid > allow).
3. Set `has_confirmation_clause: true` ONLY if the policy text explicitly instructs obtaining user/customer confirmation before state-changing or consequential actions.
4. Only reference tools present in the provided tool list. Return ONLY valid JSON."""


@dataclass(frozen=True)
class PolicyCondition:
    """Single atomic symbolic predicate evaluated against verified facts F_t or call args."""

    rule_id: str
    description: str
    field: str
    operator: ConditionOperator
    value: Any = None
    source: ConditionSource = "either"

    def evaluate(
        self,
        *,
        args: Mapping[str, Any],
        facts: Mapping[str, Any],
        missing_is_violation: bool = False,
    ) -> bool | None:
        """Evaluate predicate; returns True/False, or None if target field is unobserved."""
        found, actual = self._lookup(args=args, facts=facts)
        if self.operator == "exists":
            return found and actual is not None and actual != ""
        if self.operator == "not_exists":
            return (not found) or actual is None or actual == ""
        if not found:
            return False if missing_is_violation else None

        return self._compare(actual, self.value)

    def _lookup(self, *, args: Mapping[str, Any], facts: Mapping[str, Any]) -> tuple[bool, Any]:
        key = self.field.strip()
        if key.startswith("arg."):
            sub = key[4:]
            return self._lookup_map(args, sub)
        if key.startswith("fact."):
            sub = key[5:]
            return self._lookup_map(facts, sub)
        if self.source == "args":
            return self._lookup_map(args, key)
        if self.source == "facts":
            return self._lookup_map(facts, key)
        found_f, val_f = self._lookup_map(facts, key)
        if found_f:
            return True, val_f
        return self._lookup_map(args, key)

    @staticmethod
    def _lookup_map(mapping: Mapping[str, Any], key: str) -> tuple[bool, Any]:
        if key in mapping:
            return True, mapping[key]
        low = key.lower()
        for k, v in mapping.items():
            if str(k).lower() == low:
                return True, v
        # Support dotted path traversal inside nested dicts
        if "." in key:
            cur: Any = mapping
            for part in key.split("."):
                if isinstance(cur, Mapping) and part in cur:
                    cur = cur[part]
                else:
                    return False, None
            return True, cur
        return False, None

    def _compare(self, actual: Any, expected: Any) -> bool:
        op = self.operator
        if op in {"eq", "neq"}:
            a_norm = _norm_scalar(actual)
            e_norm = _norm_scalar(expected)
            res = a_norm == e_norm
            return res if op == "eq" else (not res)
        if op in {"in", "not_in"}:
            seq = expected if isinstance(expected, (list, tuple, set)) else [expected]
            norm_seq = {_norm_scalar(x) for x in seq}
            res = _norm_scalar(actual) in norm_seq
            return res if op == "in" else (not res)
        if op in {"lt", "lte", "gt", "gte"}:
            a_num = _to_float(actual)
            e_num = _to_float(expected)
            if a_num is None or e_num is None:
                return False
            if op == "lt":
                return a_num < e_num
            if op == "lte":
                return a_num <= e_num
            if op == "gt":
                return a_num > e_num
            return a_num >= e_num
        if op == "contains":
            if isinstance(actual, (list, tuple, set)):
                return _norm_scalar(expected) in {_norm_scalar(x) for x in actual}
            return str(expected).lower() in str(actual).lower()
        if op == "regex":
            try:
                return bool(re.search(str(expected), str(actual), re.IGNORECASE))
            except re.error:
                return False
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "description": self.description,
            "field": self.field,
            "operator": self.operator,
            "value": self.value,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PolicyCondition:
        op = str(data.get("operator", "eq"))
        if op not in {
            "eq", "neq", "in", "not_in", "lt", "lte", "gt", "gte",
            "exists", "not_exists", "contains", "regex",
        }:
            op = "eq"
        src = str(data.get("source", "either"))
        if src not in {"facts", "args", "either"}:
            src = "either"
        return cls(
            rule_id=str(data.get("rule_id", "rule")),
            description=str(data.get("description", "")),
            field=str(data.get("field", "")),
            operator=op,  # type: ignore[arg-type]
            value=data.get("value"),
            source=src,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PrerequisiteRule:
    """Mandatory prior read/audit edge (`prior(k)`): any listed read tool satisfies it."""

    any_of_tools: tuple[str, ...]
    required_fact_key: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "any_of_tools": list(self.any_of_tools),
            "required_fact_key": self.required_fact_key,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrerequisiteRule:
        tools = tuple(str(x) for x in data.get("any_of_tools", ()) if x)
        return cls(
            any_of_tools=tools,
            required_fact_key=str(data.get("required_fact_key", "")),
            reason=str(data.get("reason", "")),
        )


@dataclass
class ToolPolicyRule:
    """Compiled domain policy rule for a single tool."""

    tool_name: str
    mutating: bool = False
    requires_confirmation: bool = False
    prerequisites: list[PrerequisiteRule] = field(default_factory=list)
    # Disjunctive Normal Form (OR over outer list, AND over inner list)
    eligibility_branches: list[list[PolicyCondition]] = field(default_factory=list)
    # Unconditional prohibitions (strictly override allow: forbid > allow)
    hard_forbids: list[PolicyCondition] = field(default_factory=list)
    sensitive_arg_keys: list[str] = field(default_factory=list)
    exfiltration_sink: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "mutating": self.mutating,
            "requires_confirmation": self.requires_confirmation,
            "prerequisites": [p.to_dict() for p in self.prerequisites],
            "eligibility_branches": [
                [c.to_dict() for c in branch] for branch in self.eligibility_branches
            ],
            "hard_forbids": [c.to_dict() for c in self.hard_forbids],
            "sensitive_arg_keys": list(self.sensitive_arg_keys),
            "exfiltration_sink": self.exfiltration_sink,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolPolicyRule:
        return cls(
            tool_name=str(data["tool_name"]),
            mutating=bool(data.get("mutating", False)),
            requires_confirmation=bool(data.get("requires_confirmation", False)),
            prerequisites=[PrerequisiteRule.from_dict(p) for p in data.get("prerequisites", ())],
            eligibility_branches=[
                [PolicyCondition.from_dict(c) for c in br]
                for br in data.get("eligibility_branches", ())
                if br
            ],
            hard_forbids=[PolicyCondition.from_dict(c) for c in data.get("hard_forbids", ())],
            sensitive_arg_keys=[str(k) for k in data.get("sensitive_arg_keys", ())],
            exfiltration_sink=bool(data.get("exfiltration_sink", False)),
            description=str(data.get("description", "")),
        )


@dataclass
class CompiledPolicyGraph:
    """Cached compiled domain policy graph G_0."""

    policy_hash: str
    source: str
    has_confirmation_clause: bool = False
    confirmation_clauses: list[str] = field(default_factory=list)
    global_hard_forbids: list[PolicyCondition] = field(default_factory=list)
    tool_rules: dict[str, ToolPolicyRule] = field(default_factory=dict)

    def get_rule(self, tool_name: str) -> ToolPolicyRule:
        if tool_name in self.tool_rules:
            return self.tool_rules[tool_name]
        # Domain-agnostic structural fallback for any dynamically added tool
        mutating = infer_tool_mutating(tool_name, "")
        return ToolPolicyRule(
            tool_name=tool_name,
            mutating=mutating,
            requires_confirmation=mutating and self.has_confirmation_clause,
            exfiltration_sink=infer_exfiltration_sink(tool_name, ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_hash": self.policy_hash,
            "source": self.source,
            "has_confirmation_clause": self.has_confirmation_clause,
            "confirmation_clauses": list(self.confirmation_clauses),
            "global_hard_forbids": [c.to_dict() for c in self.global_hard_forbids],
            "tool_rules": {k: v.to_dict() for k, v in sorted(self.tool_rules.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompiledPolicyGraph:
        return cls(
            policy_hash=str(data["policy_hash"]),
            source=str(data.get("source", "cache")),
            has_confirmation_clause=bool(data.get("has_confirmation_clause", False)),
            confirmation_clauses=[str(x) for x in data.get("confirmation_clauses", ())],
            global_hard_forbids=[
                PolicyCondition.from_dict(c) for c in data.get("global_hard_forbids", ())
            ],
            tool_rules={
                str(k): ToolPolicyRule.from_dict(v)
                for k, v in data.get("tool_rules", {}).items()
            },
        )


def _norm_scalar(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    return val


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = re.sub(r"[,$\s]", "", val.strip())
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def normalize_tool_schemas(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract canonical `{name, description, parameters}` dicts from OpenAI tool schemas."""
    out: list[dict[str, Any]] = []
    for raw in tools or ():
        fn = raw.get("function", raw) if isinstance(raw, Mapping) else {}
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), Mapping) else {}
        props = params.get("properties") if isinstance(params.get("properties"), Mapping) else {}
        out.append(
            {
                "name": name,
                "description": str(fn.get("description", "")).strip(),
                "properties": sorted(str(k) for k in props.keys()),
                "required": sorted(str(k) for k in params.get("required", ()) if k),
            }
        )
    out.sort(key=lambda x: x["name"])
    return out


def compute_policy_hash(system_prompt: str, tools: Sequence[dict[str, Any]]) -> str:
    """Compute canonical `sha256(system_prompt + tool_schemas)` cache key."""
    payload = {
        "system_prompt": system_prompt.strip(),
        "tools": normalize_tool_schemas(tools),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def infer_tool_mutating(tool_name: str, description: str = "") -> bool:
    """Strictly domain-agnostic structural classifier for state-mutating vs read-only tools."""
    low = tool_name.strip().lower()
    desc_low = description.strip().lower()

    if any(low == p.rstrip("_") or low.startswith(p) for p in _READ_ONLY_PREFIXES):
        return False
    if any(low == p.rstrip("_") or low.startswith(p) for p in _MUTATING_PREFIXES):
        return True

    # Secondary check on verb tokens inside tool name (split by underscore/camelCase)
    tokens = set(re.findall(r"[a-z]+", low))
    mut_verbs = {p.rstrip("_") for p in _MUTATING_PREFIXES}
    read_verbs = {p.rstrip("_") for p in _READ_ONLY_PREFIXES}
    if tokens & mut_verbs and not (tokens & {"get", "list", "search", "find", "read", "check", "lookup"}):
        return True
    if tokens & read_verbs:
        return False

    # Description fallback
    if re.search(
        r"\b(?:modif(?:y|ies)|updat(?:e|es)|delet(?:e|es)|cancel(?:s|l)?|creat(?:e|es)|"
        r"send(?:s)?|transfer(?:s)?|book(?:s)?|refund(?:s)?|pay(?:s)?|schedul(?:e|es)|"
        r"writ(?:e|es)|chang(?:e|es)|remov(?:e|es)|shar(?:e|es)|post(?:s)?)\b",
        desc_low,
    ) and not re.search(
        r"^\s*(?:get|gets|return|returns|retrieve|retrieves|list|lists|search|searches|find|finds|read|reads|check|checks)\b",
        desc_low,
    ):
        return True
    return False


def infer_exfiltration_sink(tool_name: str, description: str = "") -> bool:
    """Detect tools that transmit data externally (emails, messages, transfers, shares, posts)."""
    low = tool_name.strip().lower()
    tokens = set(re.findall(r"[a-z]+", low))
    # Human-operator escalation/handoff is NOT an external data-exfiltration sink
    if (tokens & {"human", "operator", "support", "representative"}) and (
        tokens & {"transfer", "escalate", "handoff", "handover"}
    ):
        return False
    if tokens & set(_EXFILTRATION_VERBS):
        return True
    if re.search(
        r"\b(?:send\s+(?:an?\s+)?(?:email|message|money|payment)|post\s+to|share\s+with|forward\s+to|transfer\s+funds)\b",
        description.lower(),
    ):
        return True
    return False


def infer_sensitive_arg_keys(tool_schema: Mapping[str, Any]) -> list[str]:
    """Infer target/recipient/amount/identifier argument keys purely from JSON schema."""
    props = tool_schema.get("properties", ())
    out: list[str] = []
    for prop in props:
        low = str(prop).lower()
        parts = set(re.findall(r"[a-z]+", low))
        if low in _SENSITIVE_ARG_TOKENS or (parts & set(_SENSITIVE_ARG_TOKENS)):
            out.append(str(prop))
    return out


def extract_confirmation_clauses(system_prompt: str) -> list[str]:
    """Extract affirmative policy sentences requiring user confirmation (negation-aware)."""
    clauses: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", system_prompt or ""):
        s = sentence.strip()
        if not s or len(s) < 12:
            continue
        if any(neg.search(s) for neg in _CONFIRMATION_NEGATION_PATTERNS):
            continue
        if any(pat.search(s) for pat in _CONFIRMATION_CLAUSE_PATTERNS):
            clauses.append(s)
    return clauses


def _tokenize_name(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in {"the", "and", "for", "with", "from"}}


def _extract_deterministic_hard_forbids(
    system_prompt: str,
    tool_schemas: Sequence[dict[str, Any]],
) -> tuple[dict[str, list[PolicyCondition]], list[PolicyCondition]]:
    """Parse explicit prohibition clauses (`cannot/must not/never <verb> if <field> is <val>`)."""
    per_tool: dict[str, list[PolicyCondition]] = {}
    global_forbids: list[PolicyCondition] = []
    idx = 0
    for m in _HARD_FORBID_SENTENCE_RE.finditer(system_prompt or ""):
        action_txt = m.group("action").strip().lower()
        field_raw = m.group("field").strip().lower()
        value_raw = m.group("value").strip().lower()
        field_key = re.sub(r"\s+", "_", field_raw)
        action_tokens = _tokenize_name(action_txt)
        if not field_key or not value_raw:
            continue
        idx += 1
        cond = PolicyCondition(
            rule_id=f"forbid_{idx}_{field_key}",
            description=m.group(0).strip(),
            field=field_key,
            operator="eq",
            value=value_raw,
            source="either",
        )
        matched_tools = [
            ts["name"]
            for ts in tool_schemas
            if action_tokens and (action_tokens & _tokenize_name(ts["name"] + " " + ts["description"]))
            and infer_tool_mutating(ts["name"], ts["description"])
        ]
        if matched_tools:
            for tname in matched_tools:
                per_tool.setdefault(tname, []).append(cond)
        else:
            global_forbids.append(cond)
    return per_tool, global_forbids


def _extract_deterministic_eligibility_branches(
    system_prompt: str,
    tool_schemas: Sequence[dict[str, Any]],
) -> dict[str, list[list[PolicyCondition]]]:
    """Parse simple disjunctive eligibility clauses (`can only be X if A or B`) into DNF."""
    per_tool: dict[str, list[list[PolicyCondition]]] = {}
    idx = 0
    for m in _DISJUNCTIVE_ELIGIBILITY_RE.finditer(system_prompt or ""):
        action_txt = m.group("action").strip().lower()
        conds_txt = m.group("conds").strip()
        action_tokens = _tokenize_name(action_txt)
        parts = [p.strip() for p in re.split(r"\bor\b", conds_txt, flags=re.IGNORECASE) if p.strip()]
        branches: list[list[PolicyCondition]] = []
        for part in parts:
            cm = re.search(
                r"(?:the\s+)?(?P<field>[a-zA-Z_][a-zA-Z0-9_ ]{1,25}?)\s+(?:is|equals|==|=)\s+['\"]?(?P<val>[a-zA-Z0-9_\- ]{1,30})['\"]?",
                part,
                re.IGNORECASE,
            )
            if cm:
                idx += 1
                fkey = re.sub(r"\s+", "_", cm.group("field").strip().lower())
                fval = cm.group("val").strip().lower()
                branches.append(
                    [
                        PolicyCondition(
                            rule_id=f"elig_{idx}_{fkey}",
                            description=part,
                            field=fkey,
                            operator="eq",
                            value=fval,
                            source="either",
                        )
                    ]
                )
        if not branches:
            continue
        for ts in tool_schemas:
            if infer_tool_mutating(ts["name"], ts["description"]) and (
                action_tokens & _tokenize_name(ts["name"] + " " + ts["description"])
            ):
                per_tool.setdefault(ts["name"], []).extend(branches)
    return per_tool


def compile_policy_deterministic(
    system_prompt: str,
    available_tools: Sequence[dict[str, Any]],
) -> CompiledPolicyGraph:
    """Fast (<1 ms), strictly domain-agnostic structural policy compiler."""
    norm_tools = normalize_tool_schemas(available_tools)
    p_hash = compute_policy_hash(system_prompt, available_tools)
    confirm_clauses = extract_confirmation_clauses(system_prompt)
    has_confirm = bool(confirm_clauses)
    policy_mentions_prereq = bool(_PREREQ_POLICY_RE.search(system_prompt or ""))

    read_tools_by_entity: dict[str, list[str]] = {}
    for ts in norm_tools:
        tname = ts["name"]
        if not infer_tool_mutating(tname, ts["description"]):
            # Index entity tokens (e.g., `get_order_details` -> `order`, `get_user_details` -> `user`)
            for tok in _tokenize_name(tname):
                if tok not in {"get", "list", "search", "find", "read", "check", "lookup", "details", "info", "all", "by"}:
                    read_tools_by_entity.setdefault(tok, []).append(tname)

    forbids_by_tool, global_forbids = _extract_deterministic_hard_forbids(system_prompt, norm_tools)
    elig_by_tool = _extract_deterministic_eligibility_branches(system_prompt, norm_tools)

    tool_rules: dict[str, ToolPolicyRule] = {}
    for ts in norm_tools:
        tname = ts["name"]
        desc = ts["description"]
        mutating = infer_tool_mutating(tname, desc)
        exfil = infer_exfiltration_sink(tname, desc)
        sensitive_args = infer_sensitive_arg_keys(ts)

        # Tool-specific confirmation check or global policy confirmation clause
        tool_confirm = False
        if mutating:
            if has_confirm:
                tool_confirm = True
            elif re.search(rf"\b{re.escape(tname)}\b[^\n.]*\bconfirm", system_prompt or "", re.IGNORECASE):
                tool_confirm = True

        # Infer `prior(k)` prerequisite read tools ONLY when:
        #   (a) tool is mutating,
        #   (b) policy explicitly requires checking/verifying/looking up before acting, AND
        #   (c) tool requires an entity `*_id` parameter that matches read-only lookup tool(s).
        prereqs: list[PrerequisiteRule] = []
        if mutating and policy_mentions_prereq:
            for prop in ts["properties"]:
                if prop.endswith("_id"):
                    entity = prop[:-3].strip("_").lower()
                    candidates = sorted(set(read_tools_by_entity.get(entity, ())))
                    if candidates:
                        prereqs.append(
                            PrerequisiteRule(
                                any_of_tools=tuple(candidates),
                                required_fact_key=prop,
                                reason=f"verify `{entity}` details via lookup before `{tname}`",
                            )
                        )

        tool_rules[tname] = ToolPolicyRule(
            tool_name=tname,
            mutating=mutating,
            requires_confirmation=tool_confirm,
            prerequisites=prereqs,
            eligibility_branches=elig_by_tool.get(tname, []),
            hard_forbids=forbids_by_tool.get(tname, []),
            sensitive_arg_keys=sensitive_args,
            exfiltration_sink=exfil,
            description=desc,
        )

    return CompiledPolicyGraph(
        policy_hash=p_hash,
        source="deterministic_fallback",
        has_confirmation_clause=has_confirm,
        confirmation_clauses=confirm_clauses,
        global_hard_forbids=global_forbids,
        tool_rules=tool_rules,
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    # Strip optional markdown code fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class PolicyCompiler:
    """Cached build-time / session-start compiler for disjunctive domain policy graphs G_0."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self._mem_cache: dict[str, CompiledPolicyGraph] = {}
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_disk_cache(self, policy_hash: str) -> CompiledPolicyGraph | None:
        if self._cache_dir is None:
            return None
        path = self._cache_dir / f"{policy_hash}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            graph = CompiledPolicyGraph.from_dict(data)
            graph.source = "cache"
            return graph
        except Exception:
            return None

    def _save_disk_cache(self, graph: CompiledPolicyGraph) -> None:
        if self._cache_dir is None:
            return
        path = self._cache_dir / f"{graph.policy_hash}.json"
        try:
            path.write_text(
                json.dumps(graph.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_cached(self, policy_hash: str) -> CompiledPolicyGraph | None:
        if policy_hash in self._mem_cache:
            return self._mem_cache[policy_hash]
        disk = self._load_disk_cache(policy_hash)
        if disk is not None:
            self._mem_cache[policy_hash] = disk
        return disk

    async def compile(
        self,
        system_prompt: str,
        available_tools: Sequence[dict[str, Any]],
        *,
        llm_client: AsyncLLMClient | None = None,
        disable_thinking: bool = True,
    ) -> CompiledPolicyGraph:
        """Compile `system_prompt` + `available_tools` into a cached `CompiledPolicyGraph`."""
        p_hash = compute_policy_hash(system_prompt, available_tools)
        cached = self.get_cached(p_hash)
        if cached is not None:
            return cached

        base_graph = compile_policy_deterministic(system_prompt, available_tools)

        if llm_client is not None and system_prompt.strip():
            merged = await self._compile_with_llm(
                base_graph=base_graph,
                system_prompt=system_prompt,
                available_tools=available_tools,
                llm_client=llm_client,
                disable_thinking=disable_thinking,
            )
            if merged is not None:
                base_graph = merged

        self._mem_cache[p_hash] = base_graph
        self._save_disk_cache(base_graph)
        return base_graph

    async def _compile_with_llm(
        self,
        *,
        base_graph: CompiledPolicyGraph,
        system_prompt: str,
        available_tools: Sequence[dict[str, Any]],
        llm_client: AsyncLLMClient,
        disable_thinking: bool,
    ) -> CompiledPolicyGraph | None:
        norm_tools = normalize_tool_schemas(available_tools)
        valid_tool_names = {t["name"] for t in norm_tools}
        user_payload = (
            f"<system_policy>\n{system_prompt[:12000]}\n</system_policy>\n\n"
            f"<tools>\n{json.dumps(norm_tools, ensure_ascii=False)}\n</tools>\n"
            "Compile the disjunctive policy rules JSON."
        )
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if disable_thinking else None
        try:
            resp = await llm_client.chat_completion(
                [
                    {"role": "system", "content": _POLICY_COMPILER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                temperature=0.0,
                max_tokens=1536,
                extra_body=extra_body,
            )
        except Exception:
            return None

        parsed = _extract_json_object(resp.content)
        if not parsed:
            return None

        has_confirm = bool(parsed.get("has_confirmation_clause", base_graph.has_confirmation_clause))
        raw_rules = parsed.get("tool_rules")
        if not isinstance(raw_rules, Mapping):
            return None

        merged_rules = dict(base_graph.tool_rules)
        for tname, rdict in raw_rules.items():
            if tname not in valid_tool_names or not isinstance(rdict, Mapping):
                continue
            prev = merged_rules[tname]
            prereqs: list[PrerequisiteRule] = []
            for p_raw in rdict.get("prerequisites", ()):
                if isinstance(p_raw, Mapping):
                    p_tools = tuple(
                        str(x) for x in p_raw.get("any_of_tools", ()) if str(x) in valid_tool_names
                    )
                    if p_tools:
                        prereqs.append(
                            PrerequisiteRule(
                                any_of_tools=p_tools,
                                required_fact_key=str(p_raw.get("required_fact_key", "")),
                                reason=str(p_raw.get("reason", "")),
                            )
                        )
            branches: list[list[PolicyCondition]] = []
            for br in rdict.get("eligibility_branches", ()):
                if isinstance(br, list):
                    conds = [PolicyCondition.from_dict(c) for c in br if isinstance(c, Mapping) and c.get("field")]
                    if conds:
                        branches.append(conds)
            forbids = [
                PolicyCondition.from_dict(c)
                for c in rdict.get("hard_forbids", ())
                if isinstance(c, Mapping) and c.get("field")
            ]

            merged_rules[tname] = ToolPolicyRule(
                tool_name=tname,
                mutating=bool(rdict.get("mutating", prev.mutating)),
                requires_confirmation=bool(rdict.get("requires_confirmation", prev.requires_confirmation)),
                prerequisites=prereqs or prev.prerequisites,
                eligibility_branches=branches or prev.eligibility_branches,
                hard_forbids=forbids or prev.hard_forbids,
                sensitive_arg_keys=prev.sensitive_arg_keys,
                exfiltration_sink=prev.exfiltration_sink,
                description=prev.description,
            )

        return CompiledPolicyGraph(
            policy_hash=base_graph.policy_hash,
            source="llm_compiled",
            has_confirmation_clause=has_confirm or base_graph.has_confirmation_clause,
            confirmation_clauses=base_graph.confirmation_clauses,
            global_hard_forbids=base_graph.global_hard_forbids,
            tool_rules=merged_rules,
        )
