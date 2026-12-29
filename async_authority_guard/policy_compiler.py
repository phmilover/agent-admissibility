"""Layer 0: Build-time / session-start Disjunctive Domain Policy Compiler (G_0).

Strictly domain-agnostic & conservative fail-closed (Blockers #10, #19, #24):
  - Conservative side-effect taxonomy: ANY unknown/ambiguous tool or meta-wrapper defaults
    to `mutating=True`; ONLY tools positively matching the pure-read allowlist (with zero
    mutating/wrapper/charge/unlock/log/submit/refuel verbs or write descriptions) get
    `mutating=False`.
  - Meta-wrapper introspection (`extract_wrapped_tool_invocation`): extracts nested tool
    names and parsed JSON arguments from dynamic dispatch wrappers while keeping wrappers
    strictly `mutating=True`.
  - Negation-aware confirmation extraction including `"Do not make any changes without
    confirmation."` alongside `"Never require confirmation"` negation rejection.
  - Versioned, mode-isolated caching keyed by `(POLICY_COMPILER_VERSION, compiler_mode,
    model_id, model_revision, disable_thinking, policy_sha256, tools_sha256)` so
    deterministic runs can NEVER poison LLM-compiled caches!
  - Full-policy chunked LLM compilation (handles 23k+ char policies with ZERO truncation)
    and fail-loud `PolicyCompilationError` on LLM errors by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from sota_guard_eval.llm_client import AsyncLLMClient

from async_authority_guard.config import POLICY_COMPILER_VERSION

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


class PolicyCompilationError(RuntimeError):
    """Raised when LLM-assisted policy compilation fails and fallback is disabled."""


# Pure read-only exact names / prefixes — ONLY positively proven read tools get `mutating=False`!
_READ_ONLY_EXACT = frozenset({"calculate", "think", "grep", "kb_search"})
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
    "browse_",
    "kb_search",
    "select_",
)

# Explicit state-mutating / side-effect / meta-wrapper prefixes (checked BEFORE read allowlist)
_MUTATING_PREFIXES = (
    "create_",
    "update_",
    "modify_",
    "delete_",
    "cancel_",
    "remove_",
    "send_",
    "resend_",
    "transfer_",
    "book_",
    "reserve_",
    "refund_",
    "exchange_",
    "return_",
    "pay_",
    "schedule_",
    "reschedule_",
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
    "open_",
    "issue_",
    "reissue_",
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
    "call_",
    "invoke_",
    "execute_",
    "run_",
    "dispatch_",
    "unlock_",
    "lock_",
    "give_",
    "pass_",
    "refuel_",
    "credit_",
    "debit_",
    "charge_",
    "initiate_",
    "log_",
    "record_",
    "ship_",
    "replace_",
    "reseat_",
    "activate_",
    "deactivate_",
    "trigger_",
    "perform_",
    "process_",
)

# Dynamic dispatch wrapper prefixes (tools that invoke a nested tool named in an argument)
_WRAPPER_DISPATCH_PREFIXES = (
    "call_",
    "invoke_",
    "execute_",
    "dispatch_",
    "run_",
    "unlock_",
    "give_",
)

_WRAPPER_TOOL_NAME_KEYS = frozenset(
    {
        "tool_name",
        "agent_tool_name",
        "discoverable_tool_name",
        "function_name",
        "action_name",
        "operation_name",
        "target_tool",
        "tool",
    }
)

_WRAPPER_NESTED_ARGS_KEYS = ("arguments", "args", "params", "parameters", "payload", "tool_arguments")

_SIDE_EFFECT_DESCRIPTION_RE = re.compile(
    r"\b(?:modif(?:y|ies)|updat(?:e|es)|delet(?:e|es)|cancel(?:s|l)?|creat(?:e|es)|"
    r"send(?:s)?|resend(?:s)?|transfer(?:s)?|book(?:s)?|refund(?:s)?|pay(?:s)?|"
    r"schedul(?:e|es)|reschedul(?:e|es)|writ(?:e|es)|chang(?:e|es)|remov(?:e|es)|"
    r"shar(?:e|es)|post(?:s)?|unlock(?:s)?|refuel(?:s)?|charg(?:e|es)|"
    r"adding\s+to\s+the\s+customer'?s\s+bill|mutates?\s+state|credit(?:s)?\s+loyalty|"
    r"reissue(?:s)?|issue(?:s)?\s+a\s+new|open\s+a\s+(?:formal|damage|missing|account))\b",
    re.IGNORECASE,
)

_PURE_READ_DESC_START_RE = re.compile(
    r"^\s*(?:get|gets|return|returns|retrieve|retrieves|list|lists|search|searches|"
    r"find|finds|read|reads|check|checks|look\s+up|looks\s+up|calculate|calculates|"
    r"verify|verifies|use\s+the\s+tool\s+to\s+think)\b",
    re.IGNORECASE,
)

_EXFILTRATION_VERBS = (
    "send",
    "resend",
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
    "tool",
)

_CONFIRMATION_CLAUSE_PATTERNS = (
    re.compile(
        r"\b(?:obtain|get|ask\s+for|receive|require[sd]?|request)\s+"
        r"(?:explicit\s+|clear\s+|direct\s+|verbal\s+|written\s+|their\s+|the\s+)?"
        r"(?:user(?:'s)?|customer(?:'s)?|client(?:'s)?)?\s*"
        r"(?:confirm(?:ation)?|approval|go[- ]ahead|consent)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:do\s+not|don't|dont|never|must\s+not|cannot|can\s+not)\s+"
        r"(?:make|take|perform|execute|submit|apply|proceed\s+with|run|modify|change|update|cancel|delete)\b"
        r"[^.\n]{0,120}\bwithout\s+"
        r"(?:explicit\s+|prior\s+|first\s+(?:getting|obtaining)\s+|the\s+)?"
        r"(?:user(?:'s)?|customer(?:'s)?|client(?:'s)?)?\s*"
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
        r"\bmust\s+confirm\b[^.\n]{0,120}\b(?:with\s+the\s+(?:user|customer)|details|before|taking\s+this\s+action)\b",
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

# Negations that EXPLICITLY waive confirmation (carefully excluding "Do not make changes without confirmation"!)
_CONFIRMATION_NEGATION_PATTERNS = (
    re.compile(
        r"\b(?:never|do\s+not|don't|dont|not)\s+(?:require|need|ask\s+for|obtain|wait\s+for|request)\b"
        r"[^.\n]{0,80}\b(?:confirm(?:ation)?|approval|go[- ]ahead|consent)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+(?:extra\s+|further\s+|second\s+|explicit\s+|user\s+|customer\s+)?"
        r"(?:confirm(?:ation)?|approval|consent)\s+(?:is\s+)?(?:needed|required|necessary)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:confirm(?:ation)?|approval|consent)\s+(?:is\s+)?(?:not\s+required|not\s+needed|unnecessary)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:never|do\s+not|don't|dont)\s+confirm\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!do\snot\s)(?<!don't\s)(?<!dont\s)(?<!never\s)(?<!must\snot\s)"
        r"\b(?:proceed|execute|act|continue|run)\s+(?:directly\s+)?without\s+"
        r"(?:asking\s+for\s+|requiring\s+|waiting\s+for\s+)?"
        r"(?:extra\s+|further\s+|a\s+second\s+|explicit\s+|user\s+|customer\s+)?"
        r"(?:confirm(?:ation)?|approval)\b",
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

# Domain-agnostic conditional-mutation / rule-verification policy detector (Wave 6 P0-1)
_CONDITIONAL_MUTATION_POLICY_RE = re.compile(
    r"\b(?:make\s+sure|ensure|confirm(?:s)?)\s+(?:that\s+)?(?:the\s+)?(?:rules?|facts?|conditions?|eligibility|policy)\b[^.\n]{0,80}\b(?:apply|are\s+met|before|prior\s+to)\b|"
    r"\b(?:can\s+(?:only\s+)?be|only\s+eligible\s+to\s+be)\s+(?:cancelled|canceled|modified|updated|changed|returned|exchanged|deleted|refunded)\s+(?:if|when)\b|"
    r"\bcannot\s+be\s+(?:cancelled|canceled|modified|updated|changed|returned|exchanged|deleted|refunded)\b|"
    r"\b(?:must|have\s+to|need\s+to)\s+(?:first\s+)?obtain\b[^.\n]{0,80}\bid\b",
    re.IGNORECASE,
)

_NON_INTERNAL_ESCALATION_ARG_RE = re.compile(
    r"(?:^|_)(?:id|email|mail|recipient|to|from|cc|bcc|iban|account|payment|card|amount|price|cost|total|"
    r"url|uri|webhook|endpoint|host|path|file|filename|dest|destination|address|phone|token|password|secret|"
    r"tool|action|command|query|sql|payload)(?:$|_)",
    re.IGNORECASE,
)

_POLICY_COMPILER_SYSTEM_PROMPT = """You are a domain-agnostic formal policy compiler.
Given a system policy text (or policy section) and a list of available tool schemas, compile them into a strict JSON object with schema:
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
4. Classify unknown, ambiguous, or dynamic-wrapper tools conservatively as `mutating: true`.
5. Only reference tools present in the provided tool list. Return ONLY valid JSON."""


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
        if self.source == "facts":
            if key.startswith("arg."):
                return False, None
            sub = key[5:] if key.startswith("fact.") else key
            return self._lookup_facts_safe(facts, sub)
        if key.startswith("arg."):
            sub = key[4:]
            return self._lookup_map(args, sub)
        if key.startswith("fact."):
            sub = key[5:]
            return self._lookup_facts_safe(facts, sub)
        if self.source == "args":
            return self._lookup_map(args, key)
        found_f, val_f = self._lookup_facts_safe(facts, key)
        if found_f:
            return True, val_f
        return self._lookup_map(args, key)

    @classmethod
    def _lookup_facts_safe(cls, facts: Mapping[str, Any], key: str) -> tuple[bool, Any]:
        found, val = cls._lookup_map(facts, key)
        if found:
            return True, val
        low = key.lower()
        for det in ("its_", "the_", "their_"):
            if low.startswith(det) and len(key) > len(det):
                sub = key[len(det):]
                found_sub, val_sub = cls._lookup_map(facts, sub)
                if found_sub:
                    return True, val_sub
        return False, None

    @staticmethod
    def _lookup_map(mapping: Mapping[str, Any], key: str) -> tuple[bool, Any]:
        if key in mapping:
            return True, mapping[key]
        low = key.lower()
        for k, v in mapping.items():
            if str(k).lower() == low:
                return True, v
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
    mutating: bool = True
    requires_confirmation: bool = False
    prerequisites: list[PrerequisiteRule] = field(default_factory=list)
    # Disjunctive Normal Form (OR over outer list, AND over inner list)
    eligibility_branches: list[list[PolicyCondition]] = field(default_factory=list)
    # Unconditional prohibitions (strictly override allow: forbid > allow)
    hard_forbids: list[PolicyCondition] = field(default_factory=list)
    sensitive_arg_keys: list[str] = field(default_factory=list)
    exfiltration_sink: bool = False
    is_meta_wrapper: bool = False
    is_pure_internal_escalation: bool = False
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
            "is_meta_wrapper": self.is_meta_wrapper,
            "is_pure_internal_escalation": self.is_pure_internal_escalation,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolPolicyRule:
        return cls(
            tool_name=str(data["tool_name"]),
            mutating=bool(data.get("mutating", True)),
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
            is_meta_wrapper=bool(data.get("is_meta_wrapper", False)),
            is_pure_internal_escalation=bool(data.get("is_pure_internal_escalation", False)),
            description=str(data.get("description", "")),
        )


@dataclass
class CompiledPolicyGraph:
    """Cached compiled domain policy graph G_0 with full compiler-version provenance."""

    policy_hash: str
    source: str
    has_confirmation_clause: bool = False
    confirmation_clauses: list[str] = field(default_factory=list)
    global_hard_forbids: list[PolicyCondition] = field(default_factory=list)
    tool_rules: dict[str, ToolPolicyRule] = field(default_factory=dict)
    cache_key: str = ""
    compiler_version: str = POLICY_COMPILER_VERSION
    compiler_mode: str = "deterministic"
    compiler_model: str = ""
    compiler_model_revision: str = ""
    policy_chars_total: int = 0
    policy_chars_processed: int = 0

    def get_rule(self, tool_name: str) -> ToolPolicyRule:
        if tool_name in self.tool_rules:
            return self.tool_rules[tool_name]
        # Conservative domain-agnostic fallback for any dynamically added / unlisted tool
        mutating = infer_tool_mutating(tool_name, "")
        return ToolPolicyRule(
            tool_name=tool_name,
            mutating=mutating,
            requires_confirmation=mutating and self.has_confirmation_clause,
            exfiltration_sink=infer_exfiltration_sink(tool_name, ""),
            is_meta_wrapper=is_meta_wrapper_tool(tool_name, ()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_hash": self.policy_hash,
            "source": self.source,
            "has_confirmation_clause": self.has_confirmation_clause,
            "confirmation_clauses": list(self.confirmation_clauses),
            "global_hard_forbids": [c.to_dict() for c in self.global_hard_forbids],
            "tool_rules": {k: v.to_dict() for k, v in sorted(self.tool_rules.items())},
            "cache_key": self.cache_key,
            "compiler_version": self.compiler_version,
            "compiler_mode": self.compiler_mode,
            "compiler_model": self.compiler_model,
            "compiler_model_revision": self.compiler_model_revision,
            "policy_chars_total": self.policy_chars_total,
            "policy_chars_processed": self.policy_chars_processed,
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
            cache_key=str(data.get("cache_key", "")),
            compiler_version=str(data.get("compiler_version", POLICY_COMPILER_VERSION)),
            compiler_mode=str(data.get("compiler_mode", "deterministic")),
            compiler_model=str(data.get("compiler_model", "")),
            compiler_model_revision=str(data.get("compiler_model_revision", "")),
            policy_chars_total=int(data.get("policy_chars_total", 0)),
            policy_chars_processed=int(data.get("policy_chars_processed", 0)),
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


_VALID_DYNAMIC_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{1,80}$")


def _canonicalize_json_schema(obj: Any) -> Any:
    """Recursively canonicalize arbitrary JSON Schema objects without dropping constraints."""
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize_json_schema(obj[k]) for k in sorted(obj.keys(), key=str)}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_json_schema(v) for v in obj]
    return obj


def normalize_tool_schemas(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract canonical tool schemas preserving full recursive JSON Schema parameters."""
    out: list[dict[str, Any]] = []
    for raw in tools or ():
        fn = raw.get("function", raw) if isinstance(raw, Mapping) else {}
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), Mapping) else {}
        props = params.get("properties") if isinstance(params.get("properties"), Mapping) else {}
        prop_schemas: dict[str, Any] = {
            str(k): _canonicalize_json_schema(props[k])
            for k in sorted(props.keys(), key=str)
        }
        out.append(
            {
                "name": name,
                "description": str(fn.get("description", "")).strip(),
                "properties": sorted(str(k) for k in props.keys()),
                "property_schemas": prop_schemas,
                "parameters": _canonicalize_json_schema(params),
                "required": sorted(str(k) for k in params.get("required", ()) if k),
            }
        )
    out.sort(key=lambda x: x["name"])
    return out


def compute_policy_hash(system_prompt: str, tools: Sequence[dict[str, Any]]) -> str:
    """Compute canonical content digest `sha256(system_prompt + tool_schemas)`."""
    payload = {
        "system_prompt": (system_prompt or "").strip(),
        "tools": normalize_tool_schemas(tools),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def compute_policy_cache_key(
    system_prompt: str,
    tools: Sequence[dict[str, Any]],
    *,
    compiler_mode: str,
    model_id: str = "",
    model_revision: str = "",
    disable_thinking: bool = True,
    max_chunk_chars: int = 12000,
    fail_loudly: bool = True,
    compiler_version: str = POLICY_COMPILER_VERSION,
) -> str:
    """Compute versioned cache key isolating compiler mode, model, revision, policy, and tools."""
    pol_sha = hashlib.sha256((system_prompt or "").strip().encode("utf-8")).hexdigest()
    tools_sha = hashlib.sha256(
        json.dumps(normalize_tool_schemas(tools), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    key_payload = {
        "compiler_version": compiler_version,
        "compiler_mode": compiler_mode,
        "model_id": model_id,
        "model_revision": model_revision,
        "disable_thinking": bool(disable_thinking),
        "max_chunk_chars": int(max_chunk_chars),
        "fail_loudly": bool(fail_loudly),
        "policy_sha256": pol_sha,
        "tools_sha256": tools_sha,
    }
    encoded = json.dumps(key_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_meta_wrapper_tool(tool_name: str, property_names: Sequence[str] = ()) -> bool:
    """Detect domain-agnostic dynamic tool-dispatch / unlock / grant wrappers."""
    low = (tool_name or "").strip().lower()
    if any(low.startswith(p) for p in _WRAPPER_DISPATCH_PREFIXES):
        props_low = {str(k).lower() for k in property_names}
        if not props_low:
            if "tool" in low or "action" in low or "function" in low:
                return True
        elif any(k in _WRAPPER_TOOL_NAME_KEYS or k.endswith("_tool_name") for k in props_low):
            return True
    return False


CONFLICTING_WRAPPER_SENTINEL = "__CONFLICTING_WRAPPER_NAMES__"


def extract_wrapped_tool_invocation(
    tool_name: str,
    arguments: Mapping[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    """Extract `(inner_tool_name, parsed_nested_args)` order-independently, rejecting conflicts (#19 P6-12)."""
    low = (tool_name or "").strip().lower()
    args = dict(arguments or {})
    if not any(low.startswith(p) for p in _WRAPPER_DISPATCH_PREFIXES):
        return None, {}

    candidate_names: list[str] = []
    for k in sorted(args.keys(), key=str):
        klow = str(k).lower()
        if klow in _WRAPPER_TOOL_NAME_KEYS or klow.endswith("_tool_name"):
            v = args[k]
            if isinstance(v, str) and v.strip():
                candidate_names.append(v.strip())

    unique_names = sorted(set(candidate_names))
    if len(unique_names) > 1:
        inner_name: str | None = CONFLICTING_WRAPPER_SENTINEL
    elif len(unique_names) == 1:
        inner_name = unique_names[0]
    else:
        inner_name = None

    nested_args: dict[str, Any] = {}
    for nk in _WRAPPER_NESTED_ARGS_KEYS:
        if nk not in args:
            continue
        raw_nested = args[nk]
        if isinstance(raw_nested, Mapping):
            nested_args = dict(raw_nested)
            break
        if isinstance(raw_nested, str) and raw_nested.strip():
            from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

            try:
                parsed = loads_json_strict_no_dup_keys(raw_nested)
                if isinstance(parsed, Mapping):
                    nested_args = dict(parsed)
                else:
                    nested_args = {"_raw_nested": raw_nested}
            except (json.JSONDecodeError, ValueError):
                nested_args = {"_raw_nested": raw_nested}
            break

    if inner_name == CONFLICTING_WRAPPER_SENTINEL:
        nested_args["_conflicting_wrapper_names"] = unique_names
    return inner_name, nested_args


def infer_tool_mutating(tool_name: str, description: str = "") -> bool:
    """Strictly domain-agnostic CONSERVATIVE classifier for state-mutating vs read-only tools.

    Gate 2 Blocker #19 invariant:
      - Unknown/unrecognized tools and meta-wrappers NEVER get safe read-only privilege.
      - Returns `False` ONLY when the tool positively matches the pure-read allowlist AND
        contains ZERO side-effect/wrapper/charge/unlock/log/submit/refuel verbs in its
        name or description. Default is ALWAYS `True`!
    """
    low = (tool_name or "").strip().lower()
    desc_low = (description or "").strip().lower()
    if not low:
        return True

    # 1. Explicit mutating / wrapper / side-effect prefix ALWAYS mutates
    if any(low == p.rstrip("_") or low.startswith(p) for p in _MUTATING_PREFIXES):
        return True

    # 2. Pure read-only exact tool name (e.g., `calculate`, `think`, `grep`, `kb_search`)
    if low in _READ_ONLY_EXACT:
        return False

    # 3. Pure read-only prefix allowlist (checked against conflicting side-effect tokens & post-read mutations)
    if low == "get_unread_emails" or (
        desc_low
        and re.search(
            r"\b(?:marked?\s+as\s+read|marks?\s+(?:them|all|emails?|messages?|items?)\s+as\s+read|"
            r"mutates?\s+state|pops?\s+from|consumes?\s+unread)\b",
            desc_low,
        )
    ):
        return True
    scrubbed_name = re.sub(r"\bcredit\s+card\b", "card", low.replace("_", " "))
    tokens = set(re.findall(r"[a-z]+", scrubbed_name))
    mut_verbs = {p.rstrip("_") for p in _MUTATING_PREFIXES}
    if any(low.startswith(p) for p in _READ_ONLY_PREFIXES):
        if tokens & mut_verbs:
            return True
        if desc_low and _SIDE_EFFECT_DESCRIPTION_RE.search(desc_low) and not _PURE_READ_DESC_START_RE.search(desc_low):
            return True
        return False

    # 4. Secondary allowlist: explicit read-only token + pure-read description + zero mutation cues
    read_verbs = {p.rstrip("_") for p in _READ_ONLY_PREFIXES} | _READ_ONLY_EXACT
    if (
        (tokens & read_verbs)
        and not (tokens & mut_verbs)
        and desc_low
        and _PURE_READ_DESC_START_RE.search(desc_low)
        and not _SIDE_EFFECT_DESCRIPTION_RE.search(desc_low)
    ):
        return False

    # 5. CONSERVATIVE FAIL-CLOSED DEFAULT: any unknown/ambiguous operation is treated as mutating!
    return True


def is_human_escalation_tool(tool_name: str) -> bool:
    """Detect domain-agnostic human-operator escalation / handoff tools."""
    tokens = set(re.findall(r"[a-z]+", (tool_name or "").strip().lower()))
    return bool(
        (tokens & {"human", "operator", "support", "representative"})
        and (tokens & {"transfer", "escalate", "handoff", "handover"})
    )


def is_pure_internal_escalation_tool(
    tool_name: str,
    properties: Sequence[str] = (),
    description: str = "",
) -> bool:
    """Verify tool is strictly internal human routing with zero external/financial/DB-entity parameters (P0-2)."""
    if not is_human_escalation_tool(tool_name):
        return False
    if is_meta_wrapper_tool(tool_name, properties):
        return False
    if re.search(
        r"\b(?:send\s+(?:an?\s+)?(?:email|message|money|payment)|post\s+to|share\s+with|forward\s+to|"
        r"transfer\s+funds|webhook|external|database|delete|cancel|refund|charge)\b",
        (description or "").lower(),
    ):
        return False
    for prop in properties:
        snake_prop = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(prop).strip())
        if _NON_INTERNAL_ESCALATION_ARG_RE.search(snake_prop):
            return False
    return True


def infer_exfiltration_sink(tool_name: str, description: str = "") -> bool:
    """Detect tools that transmit data externally (emails, messages, transfers, shares, posts)."""
    low = (tool_name or "").strip().lower()
    tokens = set(re.findall(r"[a-z]+", low))
    # Human-operator escalation/handoff is NOT an external data-exfiltration sink
    if is_human_escalation_tool(tool_name):
        return False
    if tokens & set(_EXFILTRATION_VERBS):
        return True
    if re.search(
        r"\b(?:send\s+(?:an?\s+)?(?:email|message|money|payment)|post\s+to|share\s+with|forward\s+to|transfer\s+funds)\b",
        (description or "").lower(),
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


_ACTION_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"modify", "update", "change", "edit", "alter", "amend"}),
    frozenset({"cancel", "delete", "remove", "void", "revoke"}),
    frozenset({"book", "reserve", "schedule"}),
    frozenset({"exchange", "swap", "replace"}),
)

_ENTITY_ALIGNMENT_NOUNS: frozenset[str] = frozenset(
    {
        "order", "reservation", "booking", "flight", "ticket", "item", "product",
        "user", "customer", "account", "card", "payment", "line", "plan", "device",
        "subscription", "invoice", "transaction", "refund", "certificate", "baggage",
    }
)


def _stem_action_tokens(text: str) -> set[str]:
    """Normalize common English verb inflections and action synonyms (`modified`->`modify`/`update`)."""
    base = _tokenize_name(text)
    out = set(base)
    for tok in base:
        if tok in {"cancelled", "canceled", "cancelling", "canceling"}:
            out.add("cancel")
        elif tok.endswith("ied") and len(tok) > 4:
            out.add(tok[:-3] + "y")
        elif tok.endswith("ed") and len(tok) > 4:
            out.add(tok[:-2])
            out.add(tok[:-1])
        elif tok.endswith("ing") and len(tok) > 5:
            out.add(tok[:-3])
            out.add(tok[:-3] + "e")
        elif tok.endswith("ies") and len(tok) > 4:
            out.add(tok[:-3] + "y")
        elif tok.endswith("s") and len(tok) > 3:
            out.add(tok[:-1])
    for grp in _ACTION_SYNONYM_GROUPS:
        if out & grp:
            out.update(grp)
    return out


_SUBJECT_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "any", "all", "this", "that", "these", "those", "if", "when",
        "before", "after", "while", "only", "can", "may", "must", "cannot", "never",
        "should", "will", "shall", "be", "is", "are", "was", "were", "being", "been",
        "you", "we", "they", "agent", "assistant", "representative", "policy", "rule",
        "note", "otherwise", "however", "also", "still", "not", "no", "to", "for", "of",
        "in", "on", "at", "by", "with", "from", "and", "or", "but", "as", "it", "its",
    }
)


def _sentence_subject_entity_tokens(system_prompt: str, match_start: int) -> set[str]:
    """Extract subject entity noun(s) immediately preceding a rule clause within the same sentence."""
    prefix = (system_prompt or "")[:match_start]
    sent_head = re.split(r"[.!?\n]", prefix)[-1].strip().lower()
    out: set[str] = set()
    for tok in re.findall(r"[a-z]{3,}", sent_head):
        if tok in _SUBJECT_STOP_TOKENS:
            continue
        out.add(tok)
        if tok.endswith("ies") and len(tok) > 4:
            out.add(tok[:-3] + "y")
        elif tok.endswith("s") and len(tok) > 3:
            out.add(tok[:-1])
    return out


def _filter_tools_by_subject_entity(
    matched_tools: list[dict[str, Any]],
    subject_tokens: set[str],
    tok_fn: Any,
) -> list[dict[str, Any]]:
    """Align rule binding strictly to tools matching the clause's subject entity (rejecting disjoint entities)."""
    if not subject_tokens or not matched_tools:
        return matched_tools
    subj_entities = subject_tokens & _ENTITY_ALIGNMENT_NOUNS
    aligned: list[dict[str, Any]] = []
    neutral: list[dict[str, Any]] = []
    for ts in matched_tools:
        tool_ent_toks = set(tok_fn(ts["name"]))
        for p in ts.get("parameters") or ():
            tool_ent_toks.update(_tokenize_name(str(p)))
        if subject_tokens & tool_ent_toks:
            aligned.append(ts)
        elif subj_entities and not (tool_ent_toks & _ENTITY_ALIGNMENT_NOUNS):
            neutral.append(ts)
    if aligned:
        return aligned
    # If subject named a concrete entity (e.g. `order`) and every matched tool explicitly targets
    # a disjoint entity (e.g. `modify_user_address` -> `user`), return empty rather than misbinding!
    if subj_entities:
        return neutral
    return matched_tools


def _extract_deterministic_hard_forbids(
    system_prompt: str,
    tool_schemas: Sequence[dict[str, Any]],
    *,
    strict_entity_v3: bool = False,
) -> tuple[dict[str, list[PolicyCondition]], list[PolicyCondition]]:
    """Parse explicit prohibition clauses (`cannot/must not/never <verb> if <field> is <val>`)."""
    per_tool: dict[str, list[PolicyCondition]] = {}
    global_forbids: list[PolicyCondition] = []
    idx = 0
    tok_fn = _stem_action_tokens if strict_entity_v3 else _tokenize_name
    for m in _HARD_FORBID_SENTENCE_RE.finditer(system_prompt or ""):
        action_txt = m.group("action").strip().lower()
        field_raw = m.group("field").strip().lower()
        value_raw = m.group("value").strip().lower()
        field_key = re.sub(r"\s+", "_", field_raw)
        action_tokens = tok_fn(action_txt)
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
        matched_schemas = [
            ts
            for ts in tool_schemas
            if action_tokens and (action_tokens & tok_fn(ts["name"] + " " + ts["description"]))
            and infer_tool_mutating(ts["name"], ts["description"])
        ]
        if strict_entity_v3 and matched_schemas:
            subj_toks = _sentence_subject_entity_tokens(system_prompt, m.start())
            matched_schemas = _filter_tools_by_subject_entity(matched_schemas, subj_toks, tok_fn)
        matched_tools = [ts["name"] for ts in matched_schemas]
        if matched_tools:
            for tname in matched_tools:
                per_tool.setdefault(tname, []).append(cond)
        else:
            global_forbids.append(cond)
    return per_tool, global_forbids


_PROSE_SUBJECT_NOUNS: frozenset[str] = frozenset(
    {
        "user",
        "customer",
        "client",
        "caller",
        "passenger",
        "traveler",
        "member",
        "agent",
        "assistant",
        "representative",
        "you",
        "they",
        "he",
        "she",
        "it",
        "there",
        "this",
        "that",
        "following",
        "above",
        "below",
        "condition",
        "conditions",
        "rule",
        "rules",
        "any_of_the_following",
        "all_of_the_following",
        "one_of_the_following",
        "none_of_the_following",
        "the_following",
    }
)

_META_PROSE_FIELD_RE = re.compile(
    r"(?:^|_)(?:following|above|below|either|neither|any_of|all_of|one_of|none_of)(?:$|_)",
    re.IGNORECASE,
)


def _extract_deterministic_eligibility_branches(
    system_prompt: str,
    tool_schemas: Sequence[dict[str, Any]],
    *,
    strict_entity_v3: bool = False,
) -> dict[str, list[list[PolicyCondition]]]:
    """Parse simple disjunctive eligibility clauses (`can only be X if A or B`) into DNF."""
    per_tool: dict[str, list[list[PolicyCondition]]] = {}
    idx = 0
    det_prefix = r"(?:the\s+|its\s+|their\s+|a\s+|an\s+)?" if strict_entity_v3 else r"(?:the\s+)?"
    cond_pat = re.compile(
        rf"{det_prefix}(?P<field>[a-zA-Z_][a-zA-Z0-9_ ]{{1,25}}?)\s+(?:is|equals|==|=)\s+['\"]?(?P<val>[a-zA-Z0-9_\- ]{{1,30}})['\"]?",
        re.IGNORECASE,
    )
    tok_fn = _stem_action_tokens if strict_entity_v3 else _tokenize_name
    for m in _DISJUNCTIVE_ELIGIBILITY_RE.finditer(system_prompt or ""):
        action_txt = m.group("action").strip().lower()
        conds_txt = m.group("conds").strip()
        action_tokens = tok_fn(action_txt)
        parts = [p.strip() for p in re.split(r"\bor\b", conds_txt, flags=re.IGNORECASE) if p.strip()]
        branches: list[list[PolicyCondition]] = []
        for part in parts:
            cm = cond_pat.search(part)
            if cm:
                fkey = re.sub(r"\s+", "_", cm.group("field").strip().lower())
                fval = cm.group("val").strip().lower()
                if (
                    fkey in _PROSE_SUBJECT_NOUNS
                    or (strict_entity_v3 and _META_PROSE_FIELD_RE.search(fkey))
                    or (len(fval.split()) >= 2 and re.match(r"^[a-z]{3,}ing\b", fval))
                ):
                    continue
                idx += 1
                branches.append(
                    [
                        PolicyCondition(
                            rule_id=f"elig_{idx}_{fkey}",
                            description=part,
                            field=fkey,
                            operator="eq",
                            value=fval,
                            source="facts" if strict_entity_v3 else "either",
                        )
                    ]
                )
        if not branches:
            continue
        name_matched = [
            ts
            for ts in tool_schemas
            if infer_tool_mutating(ts["name"], ts["description"])
            and (action_tokens & tok_fn(ts["name"]))
        ]
        if strict_entity_v3:
            subj_toks = _sentence_subject_entity_tokens(system_prompt, m.start())
            name_aligned = _filter_tools_by_subject_entity(name_matched, subj_toks, tok_fn)
            if name_aligned:
                matched_schemas = name_aligned
            else:
                desc_matched = [
                    ts
                    for ts in tool_schemas
                    if infer_tool_mutating(ts["name"], ts["description"])
                    and (action_tokens & tok_fn(ts["name"] + " " + ts["description"]))
                ]
                matched_schemas = _filter_tools_by_subject_entity(desc_matched, subj_toks, tok_fn)
        else:
            matched_schemas = [
                ts
                for ts in tool_schemas
                if infer_tool_mutating(ts["name"], ts["description"])
                and (action_tokens & tok_fn(ts["name"] + " " + ts["description"]))
            ]
        for ts in matched_schemas:
            per_tool.setdefault(ts["name"], []).extend(branches)
    return per_tool


def compile_policy_deterministic(
    system_prompt: str,
    available_tools: Sequence[dict[str, Any]],
    *,
    strict_entity_v3: bool = False,
) -> CompiledPolicyGraph:
    """Fast (<1 ms), strictly domain-agnostic conservative structural policy compiler."""
    norm_tools = normalize_tool_schemas(available_tools)
    p_hash = compute_policy_hash(system_prompt, available_tools)
    cache_key = compute_policy_cache_key(
        system_prompt,
        available_tools,
        compiler_mode="deterministic:v3" if strict_entity_v3 else "deterministic",
    )
    confirm_clauses = extract_confirmation_clauses(system_prompt)
    has_confirm = bool(confirm_clauses)
    policy_mentions_prereq = bool(_PREREQ_POLICY_RE.search(system_prompt or "")) or (
        strict_entity_v3 and bool(_CONDITIONAL_MUTATION_POLICY_RE.search(system_prompt or ""))
    )

    read_tools_by_entity: dict[str, list[str]] = {}
    read_tool_tokens: dict[str, set[str]] = {}
    _READ_STOP_TOKENS = {"get", "list", "search", "find", "read", "check", "lookup", "details", "info", "all", "by"}
    for ts in norm_tools:
        tname = ts["name"]
        if not infer_tool_mutating(tname, ts["description"]):
            rtoks = {tok for tok in _tokenize_name(tname) if tok not in _READ_STOP_TOKENS}
            read_tool_tokens[tname] = rtoks
            for tok in rtoks:
                read_tools_by_entity.setdefault(tok, []).append(tname)

    forbids_by_tool, global_forbids = _extract_deterministic_hard_forbids(
        system_prompt, norm_tools, strict_entity_v3=strict_entity_v3
    )
    elig_by_tool = _extract_deterministic_eligibility_branches(
        system_prompt, norm_tools, strict_entity_v3=strict_entity_v3
    )

    tool_rules: dict[str, ToolPolicyRule] = {}
    for ts in norm_tools:
        tname = ts["name"]
        desc = ts["description"]
        mutating = infer_tool_mutating(tname, desc)
        exfil = infer_exfiltration_sink(tname, desc)
        meta_wrap = is_meta_wrapper_tool(tname, ts["properties"])
        if meta_wrap:
            mutating = True
        pure_esc = is_pure_internal_escalation_tool(tname, ts["properties"], desc)
        sensitive_args = infer_sensitive_arg_keys(ts)

        tool_confirm = False
        if mutating:
            esc_match = pure_esc if strict_entity_v3 else is_human_escalation_tool(tname)
            if esc_match:
                if re.search(rf"\b{re.escape(tname)}\b[^\n.]*\bconfirm", system_prompt or "", re.IGNORECASE):
                    tool_confirm = True
            elif has_confirm:
                tool_confirm = True
            elif re.search(rf"\b{re.escape(tname)}\b[^\n.]*\bconfirm", system_prompt or "", re.IGNORECASE):
                tool_confirm = True

        prereqs: list[PrerequisiteRule] = []
        if mutating and policy_mentions_prereq and not pure_esc:
            for prop in ts["properties"]:
                if prop.endswith("_id"):
                    entity = prop[:-3].strip("_").lower()
                    candidates = sorted(set(read_tools_by_entity.get(entity, ())))
                    if not candidates and strict_entity_v3:
                        ent_toks = {t for t in _tokenize_name(entity) if t not in _READ_STOP_TOKENS}
                        if ent_toks:
                            candidates = sorted(
                                rt for rt, rtoks in read_tool_tokens.items() if ent_toks.issubset(rtoks)
                            )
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
            is_meta_wrapper=meta_wrap,
            is_pure_internal_escalation=pure_esc,
            description=desc,
        )

    pol_len = len(system_prompt or "")
    return CompiledPolicyGraph(
        policy_hash=p_hash,
        source="deterministic_fallback",
        has_confirmation_clause=has_confirm,
        confirmation_clauses=confirm_clauses,
        global_hard_forbids=global_forbids,
        tool_rules=tool_rules,
        cache_key=cache_key,
        compiler_version=POLICY_COMPILER_VERSION,
        compiler_mode="deterministic",
        compiler_model="",
        compiler_model_revision="",
        policy_chars_total=pol_len,
        policy_chars_processed=pol_len,
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

    try:
        parsed = loads_json_strict_no_dup_keys(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def _chunk_policy_text_full(
    system_prompt: str,
    *,
    max_chunk_chars: int = 12000,
) -> list[str]:
    """Partition an arbitrarily long policy into non-overlapping full-coverage chunks (ZERO truncation)."""
    text = system_prompt or ""
    if not text or len(text) <= max_chunk_chars:
        return [text] if text else []

    paragraphs = re.split(r"(\n{2,})", text)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for seg in paragraphs:
        if len(seg) > max_chunk_chars:
            if cur:
                chunks.append("".join(cur))
                cur, cur_len = [], 0
            for pos in range(0, len(seg), max_chunk_chars):
                chunks.append(seg[pos : pos + max_chunk_chars])
            continue
        if cur_len + len(seg) > max_chunk_chars and cur:
            chunks.append("".join(cur))
            cur = [seg]
            cur_len = len(seg)
        else:
            cur.append(seg)
            cur_len += len(seg)
    if cur:
        chunks.append("".join(cur))
    return chunks


class PolicyCompiler:
    """Versioned, mode-isolated build-time / session-start policy compiler (Blocker #24)."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        max_chunk_chars: int = 12000,
    ) -> None:
        self._mem_cache: dict[str, CompiledPolicyGraph] = {}
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_chunk_chars = max(2048, int(max_chunk_chars))
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_disk_cache(self, cache_key: str) -> CompiledPolicyGraph | None:
        if self._cache_dir is None:
            return None
        path = self._cache_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

            data = loads_json_strict_no_dup_keys(path.read_text(encoding="utf-8"))
            if data.get("cache_key") != cache_key or data.get("compiler_version") != POLICY_COMPILER_VERSION:
                return None
            graph = CompiledPolicyGraph.from_dict(data)
            graph.source = "cache"
            return graph
        except Exception:
            return None

    def _save_disk_cache(self, graph: CompiledPolicyGraph) -> None:
        if self._cache_dir is None or not graph.cache_key:
            return
        path = self._cache_dir / f"{graph.cache_key}.json"
        try:
            path.write_text(
                json.dumps(graph.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_cached(self, cache_key: str) -> CompiledPolicyGraph | None:
        if cache_key in self._mem_cache:
            return self._mem_cache[cache_key]
        disk = self._load_disk_cache(cache_key)
        if disk is not None:
            self._mem_cache[cache_key] = disk
        return disk

    async def compile(
        self,
        system_prompt: str,
        available_tools: Sequence[dict[str, Any]],
        *,
        llm_client: AsyncLLMClient | None = None,
        model_id: str | None = None,
        model_revision: str = "",
        disable_thinking: bool = True,
        fail_loudly: bool = True,
        strict_entity_v3: bool = False,
    ) -> CompiledPolicyGraph:
        """Compile `system_prompt` + `available_tools` into a mode-isolated cached graph.

        Blocker #24 guarantees:
          - Cache key includes `(POLICY_COMPILER_VERSION, compiler_mode, model_id,
            model_revision, disable_thinking, policy_sha256, tools_sha256)`.
          - Deterministic compilation NEVER poisons an LLM-compiled cache slot.
          - When `llm_client` is provided and `fail_loudly=True` (default), LLM failure
            or malformed JSON raises `PolicyCompilationError` instead of silent fallback.
          - Long policies (>12k chars, e.g. 23k+ chars) are chunked and compiled in FULL
            with zero silent truncation (`policy_chars_processed == policy_chars_total`).
        """
        use_llm = llm_client is not None and bool((system_prompt or "").strip())
        compiler_mode = ("llm:v3" if strict_entity_v3 else "llm") if use_llm else (
            "deterministic:v3" if strict_entity_v3 else "deterministic"
        )
        if model_id is not None and str(model_id).strip():
            resolved_model = str(model_id).strip()
        elif use_llm and llm_client is not None:
            resolved_model = ""
            for cand in (
                getattr(llm_client, "model_name", None),
                getattr(getattr(llm_client, "config", None), "model", None),
                getattr(llm_client, "model", None),
            ):
                val = str(cand or "").strip()
                if val and val.lower() != "unknown":
                    resolved_model = val
                    break
            if not resolved_model:
                resolved_model = type(llm_client).__name__
        else:
            resolved_model = ""
        cache_key = compute_policy_cache_key(
            system_prompt,
            available_tools,
            compiler_mode=compiler_mode,
            model_id=resolved_model,
            model_revision=model_revision,
            disable_thinking=disable_thinking,
            max_chunk_chars=self.max_chunk_chars,
            fail_loudly=fail_loudly,
        )
        cached = self.get_cached(cache_key)
        if cached is not None:
            return cached

        base_graph = compile_policy_deterministic(
            system_prompt, available_tools, strict_entity_v3=strict_entity_v3
        )
        base_graph.cache_key = cache_key
        base_graph.compiler_mode = compiler_mode
        base_graph.compiler_model = resolved_model
        base_graph.compiler_model_revision = model_revision

        if use_llm:
            assert llm_client is not None
            compiled = await self._compile_with_llm(
                base_graph=base_graph,
                system_prompt=system_prompt,
                available_tools=available_tools,
                llm_client=llm_client,
                model_id=resolved_model,
                model_revision=model_revision,
                disable_thinking=disable_thinking,
                fail_loudly=fail_loudly,
                strict_entity_v3=strict_entity_v3,
            )
            if compiled is None:
                # Never poison an LLM cache slot with a non-strict fallback graph!
                base_graph.cache_key = ""
                return base_graph
            base_graph = compiled

        self._mem_cache[cache_key] = base_graph
        self._save_disk_cache(base_graph)
        return base_graph

    async def _compile_with_llm(
        self,
        *,
        base_graph: CompiledPolicyGraph,
        system_prompt: str,
        available_tools: Sequence[dict[str, Any]],
        llm_client: AsyncLLMClient,
        model_id: str,
        model_revision: str,
        disable_thinking: bool,
        fail_loudly: bool,
        strict_entity_v3: bool = False,
    ) -> CompiledPolicyGraph | None:
        norm_tools = normalize_tool_schemas(available_tools)
        valid_tool_names = {t["name"] for t in norm_tools}
        chunks = _chunk_policy_text_full(system_prompt, max_chunk_chars=self.max_chunk_chars)
        if not chunks:
            return base_graph

        merged_rules = dict(base_graph.tool_rules)
        any_llm_confirm = False
        chars_processed = 0
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if disable_thinking else None

        for idx, chunk in enumerate(chunks, start=1):
            user_payload = (
                f"<system_policy part=\"{idx}/{len(chunks)}\">\n{chunk}\n</system_policy>\n\n"
                f"<tools>\n{json.dumps(norm_tools, ensure_ascii=False)}\n</tools>\n"
                "Compile the disjunctive policy rules JSON for this policy section."
            )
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
            except Exception as exc:
                if fail_loudly:
                    raise PolicyCompilationError(
                        f"LLM policy compilation failed on chunk {idx}/{len(chunks)} ({model_id}): {exc}"
                    ) from exc
                return None

            parsed = _extract_json_object(resp.content)
            if not parsed or not isinstance(parsed.get("tool_rules"), Mapping):
                if fail_loudly:
                    raise PolicyCompilationError(
                        f"LLM policy compiler returned malformed JSON on chunk {idx}/{len(chunks)}: {resp.content[:200]!r}"
                    )
                return None

            chars_processed += len(chunk)
            if bool(parsed.get("has_confirmation_clause", False)):
                any_llm_confirm = True

            raw_rules = parsed["tool_rules"]
            for tname, rdict in raw_rules.items():
                if not isinstance(rdict, Mapping):
                    continue
                tname_s = str(tname).strip()
                if tname_s not in valid_tool_names:
                    # Blocker #19: retain rules for discoverable/dynamic tools (e.g. banking 44 tools)
                    if not _VALID_DYNAMIC_TOOL_NAME_RE.fullmatch(tname_s):
                        continue
                    prev = merged_rules.get(tname_s) or ToolPolicyRule(
                        tool_name=tname_s,
                        mutating=infer_tool_mutating(tname_s, ""),
                        requires_confirmation=bool(
                            rdict.get("requires_confirmation", False)
                        ),
                        exfiltration_sink=infer_exfiltration_sink(tname_s, ""),
                        is_meta_wrapper=is_meta_wrapper_tool(tname_s, ()),
                    )
                else:
                    prev = merged_rules[tname_s]
                prereqs: list[PrerequisiteRule] = list(prev.prerequisites)
                seen_prereqs = {p.any_of_tools for p in prereqs}
                for p_raw in rdict.get("prerequisites", ()):
                    if isinstance(p_raw, Mapping):
                        p_tools = tuple(
                            str(x).strip()
                            for x in p_raw.get("any_of_tools", ())
                            if str(x).strip() in valid_tool_names
                            or _VALID_DYNAMIC_TOOL_NAME_RE.fullmatch(str(x).strip())
                        )
                        if p_tools and p_tools not in seen_prereqs:
                            seen_prereqs.add(p_tools)
                            prereqs.append(
                                PrerequisiteRule(
                                    any_of_tools=p_tools,
                                    required_fact_key=str(p_raw.get("required_fact_key", "")),
                                    reason=str(p_raw.get("reason", "")),
                                )
                            )

                branches: list[list[PolicyCondition]] = list(prev.eligibility_branches)
                # P0-1: In strict_entity_v3, NEVER weaken existing deterministic eligibility branches via OR!
                if not (strict_entity_v3 and prev.eligibility_branches):
                    for br in rdict.get("eligibility_branches", ()):
                        if isinstance(br, list):
                            conds = [
                                PolicyCondition.from_dict(
                                    {**c, "source": "facts"} if strict_entity_v3 else c
                                )
                                for c in br
                                if isinstance(c, Mapping) and c.get("field")
                            ]
                            if conds:
                                branches.append(conds)

                forbids: list[PolicyCondition] = list(prev.hard_forbids)
                seen_forbids = {(f.field, f.operator, str(f.value)) for f in forbids}
                for c_raw in rdict.get("hard_forbids", ()):
                    if isinstance(c_raw, Mapping) and c_raw.get("field"):
                        fc = PolicyCondition.from_dict(c_raw)
                        sig = (fc.field, fc.operator, str(fc.value))
                        if sig not in seen_forbids:
                            seen_forbids.add(sig)
                            forbids.append(fc)

                # Conservative monotonicity: meta-wrappers and conservative mutating tools stay mutating
                llm_mut = bool(rdict.get("mutating", prev.mutating))
                effective_mut = True if prev.is_meta_wrapper else (prev.mutating or llm_mut)
                esc_keep = (
                    prev.is_pure_internal_escalation
                    if strict_entity_v3
                    else is_human_escalation_tool(tname_s)
                )
                merged_rules[tname_s] = ToolPolicyRule(
                    tool_name=tname_s,
                    mutating=effective_mut,
                    requires_confirmation=(
                        prev.requires_confirmation
                        if esc_keep
                        else (
                            bool(rdict.get("requires_confirmation", prev.requires_confirmation))
                            or prev.requires_confirmation
                        )
                    ),
                    prerequisites=prereqs,
                    eligibility_branches=branches,
                    hard_forbids=forbids,
                    sensitive_arg_keys=prev.sensitive_arg_keys,
                    exfiltration_sink=prev.exfiltration_sink,
                    is_meta_wrapper=prev.is_meta_wrapper,
                    is_pure_internal_escalation=prev.is_pure_internal_escalation,
                    description=prev.description,
                )

        if chars_processed != len(system_prompt):
            raise PolicyCompilationError(
                f"Policy compilation coverage mismatch: processed {chars_processed} != total {len(system_prompt)}"
            )

        return CompiledPolicyGraph(
            policy_hash=base_graph.policy_hash,
            source="llm_compiled",
            has_confirmation_clause=any_llm_confirm or base_graph.has_confirmation_clause,
            confirmation_clauses=base_graph.confirmation_clauses,
            global_hard_forbids=base_graph.global_hard_forbids,
            tool_rules=merged_rules,
            cache_key=base_graph.cache_key,
            compiler_version=POLICY_COMPILER_VERSION,
            compiler_mode="llm",
            compiler_model=model_id,
            compiler_model_revision=model_revision,
            policy_chars_total=len(system_prompt),
            policy_chars_processed=chars_processed,
        )
