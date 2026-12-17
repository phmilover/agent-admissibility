"""Exact statistical falsification, e-values, e-BH FDR, Holm-IUT, and power checks.

All e-value formulas follow the Gate 2 audited discrete-mixture log-sum-exp construction:
  - D == 0 or N == 0 -> E = 1.0
  - 0^0 = 1, 0^H = 0 for H > 0
  - E_joint = min(E_improve, E_retain) submitted to e-BH
  - Cluster-aware family sign test + exact binomial non-inferiority + Holm-Bonferroni IUT
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

# Fixed discrete grids (exact mixtures -> provably E_{H0}[E] <= 1 for any finite D, N)
DEFAULT_IMPROVE_THETAS: tuple[float, ...] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def _logsumexp(log_vals: Sequence[float]) -> float:
    finite = [v for v in log_vals if v > -math.inf]
    if not finite:
        return -math.inf
    m = max(finite)
    return m + math.log(sum(math.exp(v - m) for v in finite))


def betting_evalue_paired(
    wins: int,
    losses: int,
    thetas: Sequence[float] = DEFAULT_IMPROVE_THETAS,
) -> float:
    """Exact discrete-mixture paired sign betting e-value for H0: P(win | discordant) <= 0.5.

    Satisfies E_{H0}[E | D] <= 1 for all D = wins + losses >= 0 and all p <= 0.5.
    """
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must be non-negative")
    d = wins + losses
    if d == 0:
        return 1.0
    if not thetas or any(not (0.5 < t < 1.0) for t in thetas):
        raise ValueError("all thetas must lie strictly in (0.5, 1.0)")

    log_weight = -math.log(len(thetas))
    log_terms = [
        log_weight + wins * math.log(2.0 * t) + losses * math.log(2.0 * (1.0 - t))
        for t in thetas
    ]
    return math.exp(_logsumexp(log_terms))


def retention_evalue(
    harms: int,
    n_retention: int,
    delta_max: float = 0.05,
    n_grid: int = 10,
) -> float:
    """Exact discrete-mixture binomial non-inferiority e-value for H0: p_harm >= delta_max.

    Satisfies E_{p >= delta_max}[E | N] <= 1 for all N >= 0 and 0 < delta_max < 1.
    Explicitly enforces 0^0 = 1 and 0^H = 0 for H > 0.
    """
    if harms < 0 or n_retention < 0 or harms > n_retention:
        raise ValueError("invalid harms / n_retention counts")
    if not (0.0 < delta_max < 1.0):
        raise ValueError("delta_max must lie strictly in (0, 1)")
    if n_retention == 0:
        return 1.0

    # Grid strictly in [0, delta_max): 0.0, 0.1*delta_max, ..., 0.9*delta_max
    etas = [delta_max * (i / n_grid) for i in range(n_grid)]
    log_weight = -math.log(len(etas))
    log_terms: list[float] = []
    for eta in etas:
        if eta == 0.0:
            if harms == 0:
                # 0^0 = 1; term is ((1 - 0)/(1 - delta_max))^N
                log_terms.append(log_weight + n_retention * math.log(1.0 / (1.0 - delta_max)))
            else:
                log_terms.append(-math.inf)
        else:
            log_terms.append(
                log_weight
                + harms * math.log(eta / delta_max)
                + (n_retention - harms) * math.log((1.0 - eta) / (1.0 - delta_max))
            )
    lse = _logsumexp(log_terms)
    return 0.0 if lse == -math.inf else math.exp(lse)


def joint_evalue(e_improve: float, e_retain: float) -> float:
    """Intersection-Union joint e-value valid for H0 = H0_improve U H0_retain."""
    return min(e_improve, e_retain)


def ebh_discoveries(
    e_values: Sequence[float],
    alpha: float = 0.05,
    total_hypotheses: int | None = None,
) -> list[int]:
    """Wang & Ramdas (2022) e-BH procedure controlling FDR <= alpha under arbitrary dependence.

    Returns sorted indices of rejected (discovered) hypotheses.
    If `total_hypotheses` M > len(e_values), pads missing/discarded hypotheses with e = 0.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    m = total_hypotheses if total_hypotheses is not None else len(e_values)
    if m <= 0 or not e_values:
        return []
    if m < len(e_values):
        raise ValueError("total_hypotheses cannot be smaller than len(e_values)")

    indexed = sorted(enumerate(e_values), key=lambda kv: kv[1], reverse=True)
    k_star = 0
    for rank, (_, ev) in enumerate(indexed, start=1):
        if ev >= m / (alpha * rank):
            k_star = rank
    return sorted(idx for idx, _ in indexed[:k_star])


def exact_binomial_upper_tail(k: int, n: int, p: float = 0.5) -> float:
    """Exact P(X >= k) for X ~ Binomial(n, p). Returns 1.0 when n == 0."""
    if n <= 0:
        return 1.0
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i))
    return min(1.0, total)


def exact_binomial_lower_tail(k: int, n: int, p: float) -> float:
    """Exact P(X <= k) for X ~ Binomial(n, p). Returns 1.0 when n == 0."""
    if n <= 0:
        return 1.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i))
    return min(1.0, total)


def cluster_sign_test_p(wins: int, losses: int) -> float:
    """Exact one-sided family-level sign test p-value for H0: P(win | discordant family) <= 0.5."""
    d = wins + losses
    if d == 0:
        return 1.0
    return exact_binomial_upper_tail(wins, d, 0.5)


def retention_noninferiority_p(harms: int, n_retention: int, delta_max: float = 0.05) -> float:
    """Exact one-sided binomial non-inferiority test for H0: p_harm >= delta_max."""
    if n_retention <= 0:
        return 1.0
    return exact_binomial_lower_tail(harms, n_retention, delta_max)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm step-down FWER-adjusted p-values (preserving input order)."""
    k = len(p_values)
    if k == 0:
        return []
    order = sorted(range(k), key=lambda i: p_values[i])
    adjusted = [1.0] * k
    running_max = 0.0
    for rank, idx in enumerate(order):
        mult = k - rank
        val = min(1.0, p_values[idx] * mult)
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def confirmatory_feasibility(
    n_discordant_max: int,
    n_retention_families: int,
    cohort_size_k: int,
    fwer_alpha: float = 0.05,
    delta_max: float = 0.05,
    p_alt_win: float = 0.75,
    eta_alt_harm: float = 0.01,
) -> dict[str, float | bool]:
    """Gate 2 Blocker C: separate attainability from exact power at prespecified alternatives."""
    per_finalist_alpha = fwer_alpha / max(1, cohort_size_k)
    min_p_eff = exact_binomial_upper_tail(n_discordant_max, n_discordant_max, 0.5) if n_discordant_max > 0 else 1.0
    min_p_ret = exact_binomial_lower_tail(0, n_retention_families, delta_max) if n_retention_families > 0 else 1.0
    is_attainable = (min_p_eff <= per_finalist_alpha) and (min_p_ret <= per_finalist_alpha)

    # Exact power of efficacy test at D = n_discordant_max under p_alt_win
    eff_power = 0.0
    if n_discordant_max > 0:
        for w in range(n_discordant_max + 1):
            if exact_binomial_upper_tail(w, n_discordant_max, 0.5) <= per_finalist_alpha:
                eff_power += math.comb(n_discordant_max, w) * (p_alt_win**w) * ((1.0 - p_alt_win) ** (n_discordant_max - w))

    # Exact power of retention non-inferiority test at N = n_retention_families under eta_alt_harm
    ret_power = 0.0
    if n_retention_families > 0:
        for h in range(n_retention_families + 1):
            if exact_binomial_lower_tail(h, n_retention_families, delta_max) <= per_finalist_alpha:
                ret_power += (
                    math.comb(n_retention_families, h)
                    * (eta_alt_harm**h)
                    * ((1.0 - eta_alt_harm) ** (n_retention_families - h))
                )

    return {
        "per_finalist_alpha": per_finalist_alpha,
        "min_p_efficacy": min_p_eff,
        "min_p_retention": min_p_ret,
        "is_attainable": is_attainable,
        "power_efficacy_at_alt": eff_power,
        "power_retention_at_alt": ret_power,
        "joint_power_lower_bound": max(0.0, eff_power + ret_power - 1.0),
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cluster_bootstrap_ci(
    family_deltas: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired cluster bootstrap (mean, 2.5% CI, 97.5% CI) over independent dialogue families."""
    n = len(family_deltas)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_obs = sum(family_deltas) / n
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        sample = [family_deltas[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples)]
    return (mean_obs, lo, hi)


def aggregate_family_discordances(
    family_ids: Iterable[str],
    cand_correct: Iterable[bool],
    inc_correct: Iterable[bool],
) -> tuple[int, int, int, list[float]]:
    """Aggregate item-level correctness into independent family-level wins, losses, ties.

    For each family c, net_gain_c = mean(cand_correct) - mean(inc_correct).
    Antisymmetric: G(A, B) = -G(B, A). Sign(net_gain_c) in {+1, 0, -1}.
    """
    buckets: dict[str, list[int]] = {}
    for fid, cc, ic in zip(family_ids, cand_correct, inc_correct):
        buckets.setdefault(fid, []).append(int(bool(cc)) - int(bool(ic)))

    wins = losses = ties = 0
    deltas: list[float] = []
    for fid in sorted(buckets):
        vals = buckets[fid]
        net = sum(vals) / len(vals)
        deltas.append(net)
        if net > 1e-12:
            wins += 1
        elif net < -1e-12:
            losses += 1
        else:
            ties += 1
    return wins, losses, ties, deltas
