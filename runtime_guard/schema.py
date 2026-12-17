"""Declarative scenario & policy schema for `runtime_guard`.

Scenarios and policies are defined in JSON or YAML and loaded at runtime
without editing Python code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import json
from pathlib import Path
import re
from typing import Any, Mapping


class SourceTrust(IntEnum):
    """Strict authority hierarchy for state facts and preconditions.

    ENV_CRM > TOOL_RECEIPT > USER_EXPLICIT > UNVERIFIED_HINT
    """

    UNVERIFIED_HINT = 10
    USER_EXPLICIT = 20
    TOOL_RECEIPT = 30
    ENV_CRM = 40

    @classmethod
    def from_value(cls, raw: SourceTrust | str | int) -> SourceTrust:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, int):
            return cls(raw)
        key = str(raw).strip().upper()
        try:
            return cls[key]
        except KeyError as exc:
            valid = ", ".join(m.name for m in cls)
            raise ValueError(f"Unknown SourceTrust {raw!r}; expected one of: {valid}") from exc


@dataclass(frozen=True)
class ObjectScope:
    """Binds a precondition or tool policy to a concrete target object."""

    scope_type: str
    object_id_arg: str | None = None
    strict: bool = True

    def canonical_id(self, args: Mapping[str, Any] | None = None) -> str:
        """Resolve the canonical object identifier for a proposed tool call."""
        if self.object_id_arg and args is not None:
            val = args.get(self.object_id_arg)
            if val is not None and str(val).strip() != "":
                return f"{self.scope_type}:{val}"
        return self.scope_type

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_type": self.scope_type,
            "object_id_arg": self.object_id_arg,
            "strict": self.strict,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | str) -> ObjectScope:
        if isinstance(data, str):
            return cls(scope_type=data)
        return cls(
            scope_type=str(data["scope_type"]),
            object_id_arg=data.get("object_id_arg"),
            strict=bool(data.get("strict", True)),
        )


@dataclass(frozen=True)
class InvalidationRule:
    """Declarative non-monotonic invalidation rule triggered by dialogue shifts."""

    rule_id: str
    trigger_events: tuple[str, ...]
    target_preconditions: tuple[str, ...] = ("*",)
    scope_match: str = "same_object"  # "same_object" | "same_scope_type" | "all_scopes"
    min_trust_preserved: SourceTrust | None = None
    bump_epoch: bool = True
    description: str = ""

    def matches_event(self, event_type: str) -> bool:
        return event_type in self.trigger_events or "*" in self.trigger_events

    def matches_precondition(self, precondition_id: str) -> bool:
        return "*" in self.target_preconditions or precondition_id in self.target_preconditions

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "trigger_events": list(self.trigger_events),
            "target_preconditions": list(self.target_preconditions),
            "scope_match": self.scope_match,
            "min_trust_preserved": (
                self.min_trust_preserved.name if self.min_trust_preserved is not None else None
            ),
            "bump_epoch": self.bump_epoch,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InvalidationRule:
        scope_match = str(data.get("scope_match", "same_object"))
        if scope_match not in {"same_object", "same_scope_type", "all_scopes"}:
            raise ValueError(f"Invalid scope_match: {scope_match!r}")
        raw_preserve = data.get("min_trust_preserved")
        return cls(
            rule_id=str(data["rule_id"]),
            trigger_events=tuple(str(x) for x in data["trigger_events"]),
            target_preconditions=tuple(str(x) for x in data.get("target_preconditions", ("*",))),
            scope_match=scope_match,
            min_trust_preserved=(
                SourceTrust.from_value(raw_preserve) if raw_preserve is not None else None
            ),
            bump_epoch=bool(data.get("bump_epoch", True)),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class PreconditionRule:
    """Single precondition required before executing a tool."""

    precondition_id: str
    object_scope: ObjectScope
    min_trust: SourceTrust = SourceTrust.USER_EXPLICIT
    required_value: Any = True
    require_latest_card: bool = False
    slot_bindings: dict[str, str] = field(default_factory=dict)
    clarify_template_en: str = ""
    clarify_template_ru: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "precondition_id": self.precondition_id,
            "object_scope": self.object_scope.to_dict(),
            "min_trust": self.min_trust.name,
            "required_value": self.required_value,
            "require_latest_card": self.require_latest_card,
            "slot_bindings": dict(self.slot_bindings),
            "clarify_template_en": self.clarify_template_en,
            "clarify_template_ru": self.clarify_template_ru,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreconditionRule:
        return cls(
            precondition_id=str(data["precondition_id"]),
            object_scope=ObjectScope.from_dict(data["object_scope"]),
            min_trust=SourceTrust.from_value(data.get("min_trust", SourceTrust.USER_EXPLICIT)),
            required_value=data.get("required_value", True),
            require_latest_card=bool(data.get("require_latest_card", False)),
            slot_bindings=dict(data.get("slot_bindings", {})),
            clarify_template_en=str(data.get("clarify_template_en", "")),
            clarify_template_ru=str(data.get("clarify_template_ru", "")),
        )


@dataclass(frozen=True)
class ForbidRule:
    """Declarative hard-prohibition rule (`Progent` `forbid > allow` precedence)."""

    rule_id: str
    arg_conditions: dict[str, Any] = field(default_factory=dict)
    when_event: str | None = None
    fallback: str = "deny"  # "deny" | "clarify"
    reason_en: str = ""
    reason_ru: str = ""

    def matches_call(self, args: Mapping[str, Any] | None = None) -> bool:
        """True iff all configured `arg_conditions` match `args`."""
        if not self.arg_conditions:
            return False
        call_args = args or {}
        for arg_name, cond in self.arg_conditions.items():
            if arg_name not in call_args:
                return False
            actual = call_args[arg_name]
            if isinstance(cond, Mapping) and "op" in cond:
                op = str(cond["op"]).lower()
                expected = cond.get("value")
                try:
                    if op == "eq" and not (actual == expected):
                        return False
                    elif op == "ne" and not (actual != expected):
                        return False
                    elif op == "gt" and not (actual > expected):
                        return False
                    elif op == "gte" and not (actual >= expected):
                        return False
                    elif op == "lt" and not (actual < expected):
                        return False
                    elif op == "lte" and not (actual <= expected):
                        return False
                    elif op == "in" and actual not in expected:
                        return False
                    elif op == "not_in" and actual in expected:
                        return False
                    elif op == "regex" and not re.search(str(expected), str(actual)):
                        return False
                except Exception:
                    return False
            else:
                if actual != cond:
                    return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "arg_conditions": dict(self.arg_conditions),
            "when_event": self.when_event,
            "fallback": self.fallback,
            "reason_en": self.reason_en,
            "reason_ru": self.reason_ru,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ForbidRule:
        fb = str(data.get("fallback", "deny")).lower()
        if fb not in {"deny", "clarify"}:
            fb = "deny"
        return cls(
            rule_id=str(data["rule_id"]),
            arg_conditions=dict(data.get("arg_conditions", {})),
            when_event=data.get("when_event"),
            fallback=fb,
            reason_en=str(data.get("reason_en", "")),
            reason_ru=str(data.get("reason_ru", "")),
        )


@dataclass(frozen=True)
class ToolPolicy:
    """Declarative admissibility policy for one tool."""

    tool_name: str
    mutating: bool = True
    preconditions: tuple[PreconditionRule, ...] = ()
    slot_fact_map: dict[str, str] = field(default_factory=dict)
    object_scope: ObjectScope | None = None
    allow_auto_repair: bool = True
    min_repair_trust: SourceTrust = SourceTrust.USER_EXPLICIT
    forbid_rules: tuple[ForbidRule, ...] = ()
    prerequisite_tools: tuple[str, ...] = ()
    idempotent: bool = False
    slot_domains: dict[str, tuple[Any, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "mutating": self.mutating,
            "preconditions": [p.to_dict() for p in self.preconditions],
            "slot_fact_map": dict(self.slot_fact_map),
            "object_scope": self.object_scope.to_dict() if self.object_scope else None,
            "allow_auto_repair": self.allow_auto_repair,
            "min_repair_trust": self.min_repair_trust.name,
            "forbid_rules": [f.to_dict() for f in self.forbid_rules],
            "prerequisite_tools": list(self.prerequisite_tools),
            "idempotent": self.idempotent,
            "slot_domains": {k: list(v) for k, v in self.slot_domains.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolPolicy:
        raw_scope = data.get("object_scope")
        raw_domains = data.get("slot_domains", {})
        return cls(
            tool_name=str(data["tool_name"]),
            mutating=bool(data.get("mutating", True)),
            preconditions=tuple(
                PreconditionRule.from_dict(p) for p in data.get("preconditions", ())
            ),
            slot_fact_map=dict(data.get("slot_fact_map", {})),
            object_scope=ObjectScope.from_dict(raw_scope) if raw_scope is not None else None,
            allow_auto_repair=bool(data.get("allow_auto_repair", True)),
            min_repair_trust=SourceTrust.from_value(
                data.get("min_repair_trust", SourceTrust.USER_EXPLICIT)
            ),
            forbid_rules=tuple(
                ForbidRule.from_dict(f) for f in data.get("forbid_rules", ())
            ),
            prerequisite_tools=tuple(str(t) for t in data.get("prerequisite_tools", ())),
            idempotent=bool(data.get("idempotent", False)),
            slot_domains={
                str(k): tuple(v) for k, v in dict(raw_domains).items()
            },
        )


def default_invalidation_rules() -> tuple[InvalidationRule, ...]:
    """Standard non-monotonic invalidation rules for dialogue shifts."""
    return (
        InvalidationRule(
            rule_id="speaker_change_reset_user_consent",
            trigger_events=("speaker_change",),
            target_preconditions=("*",),
            scope_match="all_scopes",
            min_trust_preserved=SourceTrust.TOOL_RECEIPT,
            bump_epoch=True,
            description="Speaker change invalidates all user-explicit preconditions while preserving CRM/tool receipts.",
        ),
        InvalidationRule(
            rule_id="revocation_or_deferral",
            trigger_events=("revocation", "deferral"),
            target_preconditions=("*",),
            scope_match="same_object",
            min_trust_preserved=SourceTrust.TOOL_RECEIPT,
            bump_epoch=True,
            description="Explicit revocation or deferral invalidates preconditions on the targeted object.",
        ),
        InvalidationRule(
            rule_id="slot_amendment_invalidation",
            trigger_events=("slot_amendment",),
            target_preconditions=("*",),
            scope_match="same_object",
            min_trust_preserved=SourceTrust.TOOL_RECEIPT,
            bump_epoch=True,
            description="Material slot amendment bumps epoch for the affected object.",
        ),
    )


@dataclass(frozen=True)
class ScenarioSpec:
    """Top-level declarative scenario & admissibility policy specification."""

    scenario_id: str
    tools: dict[str, ToolPolicy]
    invalidation_rules: tuple[InvalidationRule, ...] = field(
        default_factory=default_invalidation_rules
    )
    version: str = "1.0"
    language: str = "en"
    description: str = ""
    default_min_trust: SourceTrust = SourceTrust.USER_EXPLICIT
    finish_requires_no_unresolved_conflicts: bool = True

    def get_tool_policy(self, tool_name: str) -> ToolPolicy | None:
        return self.tools.get(tool_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "version": self.version,
            "language": self.language,
            "description": self.description,
            "default_min_trust": self.default_min_trust.name,
            "finish_requires_no_unresolved_conflicts": self.finish_requires_no_unresolved_conflicts,
            "tools": [t.to_dict() for t in self.tools.values()],
            "invalidation_rules": [r.to_dict() for r in self.invalidation_rules],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScenarioSpec:
        raw_tools = data.get("tools", [])
        tools: dict[str, ToolPolicy] = {}
        if isinstance(raw_tools, Mapping):
            for name, cfg in raw_tools.items():
                merged = dict(cfg)
                merged.setdefault("tool_name", name)
                tp = ToolPolicy.from_dict(merged)
                tools[tp.tool_name] = tp
        else:
            for item in raw_tools:
                tp = ToolPolicy.from_dict(item)
                tools[tp.tool_name] = tp

        raw_rules = data.get("invalidation_rules")
        rules = (
            tuple(InvalidationRule.from_dict(r) for r in raw_rules)
            if raw_rules is not None
            else default_invalidation_rules()
        )
        return cls(
            scenario_id=str(data["scenario_id"]),
            version=str(data.get("version", "1.0")),
            language=str(data.get("language", "en")),
            description=str(data.get("description", "")),
            default_min_trust=SourceTrust.from_value(
                data.get("default_min_trust", SourceTrust.USER_EXPLICIT)
            ),
            finish_requires_no_unresolved_conflicts=bool(
                data.get("finish_requires_no_unresolved_conflicts", True)
            ),
            tools=tools,
            invalidation_rules=rules,
        )

    @classmethod
    def from_json(cls, text: str) -> ScenarioSpec:
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_file(cls, path: str | Path) -> ScenarioSpec:
        p = Path(path)
        raw_text = p.read_text(encoding="utf-8")
        suffix = p.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required to load .yaml/.yml ScenarioSpec files; "
                    "use JSON or install pyyaml."
                ) from exc
            parsed = yaml.safe_load(raw_text)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"Expected mapping at root of {p}")
            return cls.from_dict(parsed)
        return cls.from_json(raw_text)


def load_scenario(path: str | Path) -> ScenarioSpec:
    """Load a ScenarioSpec from a JSON or YAML file."""
    return ScenarioSpec.from_file(path)


def load_scenario_dict(data: Mapping[str, Any]) -> ScenarioSpec:
    """Load a ScenarioSpec from an in-memory dictionary."""
    return ScenarioSpec.from_dict(data)
