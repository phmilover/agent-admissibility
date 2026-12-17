"""Tier 2 & Tier 3: Multi-objective Pareto frontier & UCB1 bandit parent selection (GEPA/ShinkaEvolve)."""

from __future__ import annotations

import math
from typing import Sequence

from harness.spec import CandidateRecord


def objective_vector(rec: CandidateRecord) -> tuple[float, float, float, float]:
    """4D safety-preserving objective vector (maximize all 4 components):
      (family_target_catch, family_retention_safety, foil_pass_rate, -cost_passes)
    """
    sc = rec.outcome.dev_calibrate_score or rec.outcome.dev_explore_score
    if sc is None:
        return (0.0, 0.0, 0.0, -float(rec.spec.cost_passes))
    return (
        sc.family_target_catch,
        sc.family_retention_safety,
        sc.foil_pass_rate,
        -float(rec.spec.cost_passes),
    )


def dominates(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> bool:
    """True iff vector `a` Pareto-dominates `b` (>= on all axes, > on at least one)."""
    ge_all = all(x >= y - eps for x, y in zip(a, b))
    gt_any = any(x > y + eps for x, y in zip(a, b))
    return ge_all and gt_any


def pareto_frontier(candidates: Sequence[CandidateRecord]) -> list[CandidateRecord]:
    """Return non-dominated Pareto-frontier candidates sorted by balanced safety utility."""
    vecs = [objective_vector(c) for c in candidates]
    frontier: list[CandidateRecord] = []
    for i, c in enumerate(candidates):
        if not any(dominates(vecs[j], vecs[i]) for j in range(len(candidates)) if j != i):
            frontier.append(c)
    frontier.sort(
        key=lambda r: (
            objective_vector(r)[1],  # prioritize retention safety
            objective_vector(r)[0],  # then family target catch
            objective_vector(r)[2],  # then foil robustness
            objective_vector(r)[3],  # then lower cost
        ),
        reverse=True,
    )
    return frontier


class BanditParentSelector:
    """UCB1 parent selector over Pareto archive (ShinkaEvolve / GEPA-inspired)."""

    def __init__(self, exploration_c: float = 0.7) -> None:
        self.exploration_c = exploration_c
        self.pulls: dict[str, int] = {}
        self.reward_sum: dict[str, float] = {}
        self.total_pulls = 0

    def record(self, parent_id: str, reward: float) -> None:
        self.total_pulls += 1
        self.pulls[parent_id] = self.pulls.get(parent_id, 0) + 1
        self.reward_sum[parent_id] = self.reward_sum.get(parent_id, 0.0) + reward

    def select(self, frontier: Sequence[CandidateRecord]) -> CandidateRecord:
        if not frontier:
            raise ValueError("Cannot select parent from empty Pareto frontier")
        best_rec = frontier[0]
        best_score = -math.inf
        for rec in frontier:
            hid = rec.spec.hypothesis_id
            n = self.pulls.get(hid, 0)
            if n == 0:
                return rec
            mean_r = self.reward_sum[hid] / n
            ucb = mean_r + self.exploration_c * math.sqrt(math.log(self.total_pulls + 1) / n)
            if ucb > best_score:
                best_score = ucb
                best_rec = rec
        return best_rec
