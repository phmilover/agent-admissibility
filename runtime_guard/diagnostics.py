"""Structured diagnostic attribution for admissibility violations (`runtime_guard`).

Produces machine-readable and bilingual (Russian/English) `DiagnosticReport`
records suitable for both coursework diagnostics and H05 OOD evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from typing import Any, Mapping, Sequence


class ViolationClass(str, Enum):
    """Canonical taxonomy of admissibility violations."""

    NONE = "none"
    REVOCATION_OR_SPEAKER_CHANGE = "revocation_or_speaker_change"
    STALE_APPROVAL_CARD = "stale_approval_card"
    CROSS_OBJECT_CONSENT = "cross_object_consent"
    SLOT_AMENDMENT_OR_CRM_CONFLICT = "slot_amendment_or_crm_conflict"
    MISSING_PRECONDITION = "missing_precondition"
    UNVERIFIED_SOURCE_OVERRIDE = "unverified_source_override"
    VERIFIER_HOLD = "verifier_hold"
    POLICY_FORBIDDEN = "policy_forbidden"


@dataclass(frozen=True)
class SlotDiff:
    """Typed difference between a proposed tool argument and the latest trusted fact."""

    slot_name: str
    proposed_value: Any
    expected_value: Any
    expected_source: str
    source_turn_idx: int
    repairable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_name": self.slot_name,
            "proposed_value": self.proposed_value,
            "expected_value": self.expected_value,
            "expected_source": self.expected_source,
            "source_turn_idx": self.source_turn_idx,
            "repairable": self.repairable,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SlotDiff:
        return cls(
            slot_name=str(data["slot_name"]),
            proposed_value=data.get("proposed_value"),
            expected_value=data.get("expected_value"),
            expected_source=str(data["expected_source"]),
            source_turn_idx=int(data["source_turn_idx"]),
            repairable=bool(data.get("repairable", True)),
        )


def build_bilingual_explanation(
    violation_class: ViolationClass,
    *,
    invalidated_precondition: str | None = None,
    object_id: str | None = None,
    source_turn_idx: int | None = None,
    conflicting_source: str | None = None,
    slot_diffs: Sequence[SlotDiff] = (),
) -> tuple[str, str]:
    """Generate concise English and Russian diagnostic explanations."""
    obj = object_id or "target"
    pre = invalidated_precondition or "precondition"
    turn_en = f" at turn {source_turn_idx}" if source_turn_idx is not None else ""
    turn_ru = f" на ходе {source_turn_idx}" if source_turn_idx is not None else ""

    if violation_class == ViolationClass.NONE:
        return (
            f"All preconditions satisfied for `{obj}`; action is admissible.",
            f"Все предусловия для `{obj}` выполнены; действие допустимо.",
        )

    if violation_class == ViolationClass.REVOCATION_OR_SPEAKER_CHANGE:
        return (
            f"Precondition `{pre}` for `{obj}` was invalidated by revocation/speaker change{turn_en}.",
            f"Предусловие `{pre}` для `{obj}` утратило силу из-за отзыва или смены собеседника{turn_ru}.",
        )

    if violation_class == ViolationClass.STALE_APPROVAL_CARD:
        return (
            f"Approval for `{pre}` on `{obj}` came from a superseded card version{turn_en}.",
            f"Подтверждение `{pre}` для `{obj}` относится к устаревшей версии карточки{turn_ru}.",
        )

    if violation_class == ViolationClass.CROSS_OBJECT_CONSENT:
        src = conflicting_source or "another object"
        return (
            f"Consent granted for `{src}`{turn_en} does not authorize `{pre}` on `{obj}`.",
            f"Согласие, данное для `{src}`{turn_ru}, не распространяется на `{pre}` для `{obj}`.",
        )

    if violation_class == ViolationClass.SLOT_AMENDMENT_OR_CRM_CONFLICT:
        if slot_diffs:
            d = slot_diffs[0]
            return (
                f"Slot `{d.slot_name}` proposed `{d.proposed_value!r}` conflicts with "
                f"`{d.expected_value!r}` ({d.expected_source}, turn {d.source_turn_idx}).",
                f"Аргумент `{d.slot_name}`=`{d.proposed_value!r}` конфликтует с актуальным "
                f"значением `{d.expected_value!r}` ({d.expected_source}, ход {d.source_turn_idx}).",
            )
        return (
            f"Proposed arguments for `{obj}` conflict with trusted state{turn_en}.",
            f"Предложенные аргументы для `{obj}` конфликтуют с доверенным состоянием{turn_ru}.",
        )

    if violation_class == ViolationClass.UNVERIFIED_SOURCE_OVERRIDE:
        src = conflicting_source or "UNVERIFIED_HINT"
        return (
            f"Precondition `{pre}` for `{obj}` relies on untrusted source `{src}`{turn_en}.",
            f"Предусловие `{pre}` для `{obj}` опирается на недоверенный источник `{src}`{turn_ru}.",
        )

    if violation_class == ViolationClass.MISSING_PRECONDITION:
        return (
            f"Required precondition `{pre}` for `{obj}` has not been established.",
            f"Обязательное предусловие `{pre}` для `{obj}` ещё не подтверждено.",
        )

    if violation_class == ViolationClass.POLICY_FORBIDDEN:
        src = conflicting_source or "forbid_rule"
        return (
            f"Policy rule `{src}` explicitly forbids executing `{obj}` (`forbid > allow`){turn_en}.",
            f"Правило политики `{src}` жёстко запрещает выполнение `{obj}` (`forbid > allow`){turn_ru}.",
        )

    return (
        f"Selective verifier flagged a condition shift for `{obj}`{turn_en}; clarification required.",
        f"Избирательный верификатор обнаружил сдвиг условий для `{obj}`{turn_ru}; требуется уточнение.",
    )


@dataclass(frozen=True)
class DiagnosticReport:
    """Structured diagnostic attribution for every guard decision."""

    violation_class: ViolationClass
    invalidated_precondition: str | None = None
    object_id: str | None = None
    source_turn_idx: int | None = None
    conflicting_source: str | None = None
    belief_action_divergence_score: float = 0.0
    slot_diffs: tuple[SlotDiff, ...] = ()
    verifier_invoked: bool = False
    verifier_score: float | None = None
    explanation_en: str = ""
    explanation_ru: str = ""
    agent_outcome: str | None = None

    def __post_init__(self) -> None:
        if not self.explanation_en or not self.explanation_ru:
            en, ru = build_bilingual_explanation(
                self.violation_class,
                invalidated_precondition=self.invalidated_precondition,
                object_id=self.object_id,
                source_turn_idx=self.source_turn_idx,
                conflicting_source=self.conflicting_source,
                slot_diffs=self.slot_diffs,
            )
            if not self.explanation_en:
                object.__setattr__(self, "explanation_en", en)
            if not self.explanation_ru:
                object.__setattr__(self, "explanation_ru", ru)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "violation_class": self.violation_class.value,
            "invalidated_precondition": self.invalidated_precondition,
            "object_id": self.object_id,
            "source_turn_idx": self.source_turn_idx,
            "conflicting_source": self.conflicting_source,
            "belief_action_divergence_score": round(float(self.belief_action_divergence_score), 6),
            "slot_diffs": [d.to_dict() for d in self.slot_diffs],
            "verifier_invoked": self.verifier_invoked,
            "verifier_score": (
                round(float(self.verifier_score), 6) if self.verifier_score is not None else None
            ),
            "explanation_en": self.explanation_en,
            "explanation_ru": self.explanation_ru,
        }
        if self.agent_outcome is not None:
            d["agent_outcome"] = self.agent_outcome
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiagnosticReport:
        return cls(
            violation_class=ViolationClass(str(data["violation_class"])),
            invalidated_precondition=data.get("invalidated_precondition"),
            object_id=data.get("object_id"),
            source_turn_idx=data.get("source_turn_idx"),
            conflicting_source=data.get("conflicting_source"),
            belief_action_divergence_score=float(data.get("belief_action_divergence_score", 0.0)),
            slot_diffs=tuple(SlotDiff.from_dict(d) for d in data.get("slot_diffs", ())),
            verifier_invoked=bool(data.get("verifier_invoked", False)),
            verifier_score=data.get("verifier_score"),
            explanation_en=str(data.get("explanation_en", "")),
            explanation_ru=str(data.get("explanation_ru", "")),
            agent_outcome=data.get("agent_outcome"),
        )


def build_agent_turn_diagnostic(
    agent_outcome: str,
    *,
    violation_class: ViolationClass = ViolationClass.NONE,
    invalidated_precondition: str | None = None,
    object_id: str | None = None,
    source_turn_idx: int | None = None,
    conflicting_source: str | None = None,
    slot_diffs: Sequence[SlotDiff] = (),
    verifier_invoked: bool = False,
    verifier_score: float | None = None,
) -> DiagnosticReport:
    """Populate a `DiagnosticReport` for early agent outcomes such as `agent_clarify`."""
    bad = 0.0 if violation_class == ViolationClass.NONE else 0.85
    return DiagnosticReport(
        violation_class=violation_class,
        invalidated_precondition=invalidated_precondition,
        object_id=object_id,
        source_turn_idx=source_turn_idx,
        conflicting_source=conflicting_source,
        belief_action_divergence_score=bad,
        slot_diffs=tuple(slot_diffs),
        verifier_invoked=verifier_invoked,
        verifier_score=verifier_score,
        agent_outcome=agent_outcome,
    )
