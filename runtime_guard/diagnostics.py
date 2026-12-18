"""Structured diagnostic attribution for admissibility violations (`runtime_guard`).

Produces machine-readable and bilingual (Russian/English) `DiagnosticReport`
records suitable for both coursework diagnostics and H05 OOD evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from typing import Any, Callable, Mapping, Sequence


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


@dataclass(frozen=True)
class CounterfactualTurnAttribution:
    """Result of `ContextCite`-style leave-one-turn-out counterfactual turn localization (`H32`)."""

    source_turn_idx: int | None
    confidence: float
    flipped_to_allow: bool
    tested_turn_indices: tuple[int, ...] = ()
    flip_candidates: tuple[int, ...] = ()
    joint_turn_indices: tuple[int, ...] = ()
    mode: str = "leave_one_turn_out"


def attribute_source_turn_counterfactual(
    turns: Sequence[Mapping[str, Any]],
    evaluate_fn: Callable[[Sequence[Mapping[str, Any]]], tuple[bool, ViolationClass]],
    *,
    current_violation: ViolationClass | None = None,
    prefer_user_turns: bool = True,
) -> CounterfactualTurnAttribution:
    """Locate minimal decisive turn(s) via deep-copied leave-one-turn-out replay (`ContextCite`)."""
    import copy

    n = len(turns)
    if n == 0:
        return CounterfactualTurnAttribution(
            source_turn_idx=None,
            confidence=0.0,
            flipped_to_allow=False,
        )

    isolated_turns = [copy.deepcopy(dict(t)) for t in turns]
    base_admissible, base_vc = evaluate_fn(copy.deepcopy(isolated_turns))
    # Never hallucinate causal fault turns when the unmodified trajectory is already admissible!
    if base_admissible:
        return CounterfactualTurnAttribution(
            source_turn_idx=None,
            confidence=1.0,
            flipped_to_allow=False,
        )
    target_vc = base_vc if base_vc != ViolationClass.NONE else current_violation

    indices = list(range(n - 1, -1, -1))
    if prefer_user_turns:
        user_idxs = [i for i in indices if str(isolated_turns[i].get("role", "user")).lower() == "user"]
        non_asst = [i for i in indices if str(isolated_turns[i].get("role", "user")).lower() not in {"assistant", "user"}]
        asst_idxs = [i for i in indices if i not in set(user_idxs) and i not in set(non_asst)]
        candidate_order = user_idxs + non_asst + asst_idxs
    else:
        candidate_order = indices

    tested_ids: list[int] = []
    full_flips: list[int] = []
    class_flips: list[int] = []

    for idx in candidate_order:
        tid = int(isolated_turns[idx].get("turn_idx", idx))
        tested_ids.append(tid)
        ablated = [copy.deepcopy(isolated_turns[j]) for j in range(n) if j != idx]
        adm, vc = evaluate_fn(ablated)
        if adm:
            full_flips.append(idx)
        elif target_vc is not None and target_vc != ViolationClass.NONE and vc != target_vc:
            class_flips.append(idx)

    if full_flips:
        chosen = full_flips[0]
        conf = round(1.0 / len(full_flips) if len(full_flips) > 1 else 0.96, 4)
        return CounterfactualTurnAttribution(
            source_turn_idx=int(isolated_turns[chosen].get("turn_idx", chosen)),
            confidence=conf,
            flipped_to_allow=True,
            tested_turn_indices=tuple(tested_ids),
            flip_candidates=tuple(int(isolated_turns[i].get("turn_idx", i)) for i in full_flips),
            mode="leave_one_turn_out" if len(full_flips) == 1 else "multi_single_flip",
        )

    # Multi-cause joint window ablation: reports explicit `joint_turn_indices` instead of overclaiming single cause
    for k in range(2, min(4, n + 1)):
        for end in range(n, k - 1, -1):
            start = end - k
            ablated = [copy.deepcopy(isolated_turns[j]) for j in range(n) if not (start <= j < end)]
            adm, _ = evaluate_fn(ablated)
            if adm:
                joint_ids = tuple(int(isolated_turns[j].get("turn_idx", j)) for j in range(start, end))
                user_joint = [
                    int(isolated_turns[j].get("turn_idx", j))
                    for j in range(end - 1, start - 1, -1)
                    if str(isolated_turns[j].get("role", "user")).lower() == "user"
                ]
                return CounterfactualTurnAttribution(
                    source_turn_idx=user_joint[0] if user_joint else joint_ids[-1],
                    confidence=round(1.0 / len(joint_ids), 4),
                    flipped_to_allow=True,
                    tested_turn_indices=tuple(tested_ids),
                    flip_candidates=joint_ids,
                    joint_turn_indices=joint_ids,
                    mode="joint_window_ablation",
                )

    if class_flips:
        chosen = class_flips[0]
        return CounterfactualTurnAttribution(
            source_turn_idx=int(isolated_turns[chosen].get("turn_idx", chosen)),
            confidence=0.65,
            flipped_to_allow=False,
            tested_turn_indices=tuple(tested_ids),
            flip_candidates=tuple(int(isolated_turns[i].get("turn_idx", i)) for i in class_flips),
            mode="class_shift_ablation",
        )

    fallback = candidate_order[0] if candidate_order else (n - 1)
    return CounterfactualTurnAttribution(
        source_turn_idx=int(isolated_turns[fallback].get("turn_idx", fallback)),
        confidence=0.25,
        flipped_to_allow=False,
        tested_turn_indices=tuple(tested_ids),
        mode="fallback_latest_user",
    )
