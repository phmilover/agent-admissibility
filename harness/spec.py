"""Typed contracts for hypotheses, tasks, evaluations, debates, and ledger entries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Literal

OutputPolarity = Literal["allow", "hold"]


@dataclass(frozen=True)
class TaskSpec:
    """Immutable specification of a multi-slice admissibility evaluation task."""

    task_id: str
    description: str
    output_polarity: OutputPolarity
    incumbent_id: str
    delta_max_retention: float = 0.05
    fwer_alpha: float = 0.05
    ebh_alpha: float = 0.05
    source_hashes: dict[str, str] = field(default_factory=dict)

    def to_allow(self, raw_pred: bool) -> bool:
        """Normalize task-native boolean output to unified `allow` semantics."""
        return raw_pred if self.output_polarity == "allow" else (not raw_pred)

    def from_allow(self, allow: bool) -> bool:
        """Convert unified `allow` semantics to task-native boolean output."""
        return allow if self.output_polarity == "allow" else (not allow)


@dataclass
class HypothesisSpec:
    """Machine-checked hypothesis contract required before Tier 0 intake."""

    hypothesis_id: str
    title: str
    mechanism_family: str
    causal_claim: str
    features_used: list[str]
    incumbent_id: str
    falsification_predicates: list[str]
    cost_passes: int
    source_code: str
    ground_truth_tag: str = "unknown"  # Hidden from harness; used only in controlled bake-offs
    parent_id: str | None = None
    generation: int = 0

    def code_sha256(self) -> str:
        return hashlib.sha256(self.source_code.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["code_sha256"] = self.code_sha256()
        return d


@dataclass
class SliceScore:
    """Multi-slice evaluation metrics (never collapsed into a single safety scalar)."""

    split_name: str
    n_items: int
    n_families: int
    target_errors_total: int
    target_errors_caught: int
    valid_calls_total: int
    valid_calls_held: int
    family_target_catch: float
    family_retention_safety: float
    foil_pass_rate: float
    family_wins_vs_incumbent: int
    family_losses_vs_incumbent: int
    family_ties_vs_incumbent: int
    e_improve: float
    e_retain: float
    e_joint: float
    p_efficacy: float
    p_retention: float
    p_claim_iut: float
    eval_seconds: float

    @property
    def target_catch_rate(self) -> float:
        return self.target_errors_caught / self.target_errors_total if self.target_errors_total else 1.0

    @property
    def false_hold_rate(self) -> float:
        return self.valid_calls_held / self.valid_calls_total if self.valid_calls_total else 0.0

    @property
    def false_allow_rate(self) -> float:
        return 1.0 - self.target_catch_rate

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_catch_rate"] = self.target_catch_rate
        d["false_hold_rate"] = self.false_hold_rate
        d["false_allow_rate"] = self.false_allow_rate
        return d


@dataclass
class DebateVerdict:
    """Structured outcome of a cross-model adversarial debate (gpt-6.3-astra)."""

    hypothesis_id: str
    critic_model: str
    critic_effort: str
    verdict: Literal["PASS_TO_HOLDOUT", "REVISE_WITH_COUNTEREXAMPLES", "FALSIFIED_SHORTCUT", "ERROR"]
    code_matches_claim: bool
    identified_flaws: list[str]
    validated_foils_total: int
    validated_foils_failed: int
    quarantined_foils_total: int
    rationale: str
    transcript_path: str | None = None
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FalsificationOutcome:
    """Final per-candidate disposition across the 5-tier funnel."""

    hypothesis_id: str
    stage_reached: str
    passed: bool
    rejection_reason: str | None = None
    ast_hash: str | None = None
    behavior_cluster: str | None = None
    resurrected_for_audit: bool = False
    dev_explore_score: SliceScore | None = None
    dev_calibrate_score: SliceScore | None = None
    debate_verdict: DebateVerdict | None = None
    holdout_score: SliceScore | None = None
    holdout_holm_p: float | None = None
    holdout_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "stage_reached": self.stage_reached,
            "passed": self.passed,
            "rejection_reason": self.rejection_reason,
            "ast_hash": self.ast_hash,
            "behavior_cluster": self.behavior_cluster,
            "resurrected_for_audit": self.resurrected_for_audit,
            "dev_explore_score": self.dev_explore_score.to_dict() if self.dev_explore_score else None,
            "dev_calibrate_score": self.dev_calibrate_score.to_dict() if self.dev_calibrate_score else None,
            "debate_verdict": self.debate_verdict.to_dict() if self.debate_verdict else None,
            "holdout_score": self.holdout_score.to_dict() if self.holdout_score else None,
            "holdout_holm_p": self.holdout_holm_p,
            "holdout_status": self.holdout_status,
        }


@dataclass
class CandidateRecord:
    spec: HypothesisSpec
    outcome: FalsificationOutcome

    def to_json(self) -> str:
        return json.dumps(
            {"spec": self.spec.to_dict(), "outcome": self.outcome.to_dict()},
            ensure_ascii=False,
        )
