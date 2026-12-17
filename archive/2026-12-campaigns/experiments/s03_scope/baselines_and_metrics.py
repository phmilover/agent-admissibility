"""Same-capacity baselines (d=8), credible nulls, and statistical evaluation metrics for S03 scope track."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from mechanisms_lex_scope import extract_call_arg_strings, tokenize_words

SEED = 7241


# =============================================================================
# Same-Capacity Supervised Baselines (d = 8) & Credible Nulls
# =============================================================================


class SameCapBow8DExtractor:
    """B3_samecap_bow_8d: 8-dim TruncatedSVD of word (1,2)-gram TF-IDF on (question, reply)."""

    name = "B3_samecap_bow_8d"

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed
        self.vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=8, random_state=seed)

    def _doc(self, obs: dict) -> str:
        return f"Q: {obs.get('question', '')} || R: {obs.get('reply', '')}"

    def fit(self, fit_rows: list[dict]) -> "SameCapBow8DExtractor":
        X = self.vec.fit_transform([self._doc(r) for r in fit_rows])
        self.svd.fit(X)
        return self

    def extract_batch(self, obs_list: list[dict]) -> np.ndarray:
        X = self.vec.transform([self._doc(o) for o in obs_list])
        return np.asarray(self.svd.transform(X), dtype=np.float64)


class SameCapSurface8DExtractor:
    """B4_samecap_surface_8d: 8 generic domain-agnostic surface statistics."""

    name = "B4_samecap_surface_8d"

    def extract(self, obs: dict) -> np.ndarray:
        q = obs.get("question", "")
        r = obs.get("reply", "")
        qt = tokenize_words(q)
        rt = tokenize_words(r)
        qs, rs = set(qt), set(rt)
        jac = len(qs & rs) / max(1, len(qs | rs))

        # Char-3gram cosine
        qc = Counter(q.casefold()[i : i + 3] for i in range(max(0, len(q) - 2)))
        rc = Counter(r.casefold()[i : i + 3] for i in range(max(0, len(r) - 2)))
        dot = sum(v * rc.get(k, 0) for k, v in qc.items())
        c3_cos = dot / max(1e-9, math.sqrt(sum(v * v for v in qc.values()) * sum(v * v for v in rc.values())))

        q_digs = len(re.findall(r"\d+", q))
        r_digs = len(re.findall(r"\d+", r))
        upper_ratio = sum(1 for ch in r if ch.isupper()) / max(1, len(r))

        return np.array([
            min(len(rt), 30) / 30.0,
            min(len(qt), 50) / 50.0,
            min(len(rt) / max(1, len(qt)), 2.0) / 2.0,
            jac,
            c3_cos,
            float(np.clip((r_digs - q_digs) / 5.0, -1.0, 1.0)),
            1.0 if "?" in r else (0.5 if "!" in r else 0.0),
            upper_ratio,
        ], dtype=np.float64)

    def extract_batch(self, obs_list: list[dict]) -> np.ndarray:
        return np.vstack([self.extract(o) for o in obs_list])


class NullRandom8DExtractor:
    """NULL_random_8d: Deterministic seeded Gaussian noise features (8-dim) testing zero overfitting gain."""

    name = "NULL_random_8d"

    def extract(self, obs: dict) -> np.ndarray:
        h = hashlib.sha256((obs.get("question", "") + "||" + obs.get("reply", "")).encode("utf-8")).digest()
        seed_int = int.from_bytes(h[:8], "little") % (2**32)
        rng = np.random.default_rng(seed_int)
        return rng.standard_normal(8).astype(np.float64)

    def extract_batch(self, obs_list: list[dict]) -> np.ndarray:
        return np.vstack([self.extract(o) for o in obs_list])


class NullPrefixOnly8DExtractor:
    """NULL_prefix_only: Strictly (question, candidate_call) features with ZERO access to reply."""

    name = "NULL_prefix_only"

    def extract(self, obs: dict) -> np.ndarray:
        q = obs.get("question", "")
        qt = tokenize_words(q)
        args = extract_call_arg_strings(obs)
        val_lens = [len(tokenize_words(v)) for _, v in args]
        n_digs = len(re.findall(r"\d+", q))
        return np.array([
            min(len(qt), 50) / 50.0,
            min(len(q), 300) / 300.0,
            min(len(args), 8) / 8.0,
            (float(np.mean(val_lens)) / 4.0) if val_lens else 0.0,
            (max(val_lens) / 5.0) if val_lens else 0.0,
            min(n_digs, 8) / 8.0,
            1.0 if "?" in q else 0.0,
            min(len(obs.get("turns", [])), 20) / 20.0,
        ], dtype=np.float64)

    def extract_batch(self, obs_list: list[dict]) -> np.ndarray:
        return np.vstack([self.extract(o) for o in obs_list])


# =============================================================================
# Statistical Evaluation, Uncertainty (Wilson & Cluster Bootstrap) & Multiplicity
# =============================================================================


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def matched_coverage_risk(y_allow: np.ndarray, scores: np.ndarray, target_cov: float = 0.85) -> float:
    """Selective risk (FPR on accepted set) at exact matched coverage `target_cov` with fractional tie-break."""
    n = len(y_allow)
    if n == 0:
        return 0.0
    k_target = target_cov * n
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y_allow[order]
    # Exact tie-group fractional acceptance
    acc_total = 0.0
    err_total = 0.0
    i = 0
    while i < n and acc_total < k_target - 1e-12:
        j = i + 1
        while j < n and abs(s_sorted[j] - s_sorted[i]) <= 1e-12:
            j += 1
        grp_len = j - i
        grp_err = float(np.sum(y_sorted[i:j] == 0))
        need = k_target - acc_total
        if grp_len <= need:
            acc_total += grp_len
            err_total += grp_err
        else:
            frac = need / grp_len
            acc_total += need
            err_total += frac * grp_err
        i = j
    return err_total / max(acc_total, 1e-12)


def exact_mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact two-sided binomial McNemar test on paired correctness arrays (A vs B)."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    wins_a = int(np.sum(a & (~b)))
    wins_b = int(np.sum((~a) & b))
    n_disc = wins_a + wins_b
    p_val = float(binomtest(wins_a, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"wins_a": wins_a, "wins_b": wins_b, "n_disc": n_disc, "p_value": p_val}


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[k] = running_max
    return adjusted


def evaluate_suite(
    rows: list[dict],
    preds: list[str],
    scores: np.ndarray,
    is_paired: bool = False,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict:
    """Compute complete metrics with Wilson CIs, cluster-bootstrap BalAcc CI, cost sensitivity, and pairs."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    y_allow = np.array([1 if r["gold"] == "allow" else 0 for r in rows], dtype=np.int64)
    p_allow = np.array([1 if p == "allow" else 0 for p in preds], dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)

    n_allow = int(np.sum(y_allow == 1))
    n_hold = int(np.sum(y_allow == 0))
    fa = int(np.sum((y_allow == 0) & (p_allow == 1)))
    fh = int(np.sum((y_allow == 1) & (p_allow == 0)))
    fpr = fa / n_hold if n_hold > 0 else 0.0
    frr = fh / n_allow if n_allow > 0 else 0.0
    bal_acc = 0.5 * ((1.0 - fpr) + (1.0 - frr))
    acc = (n - fa - fh) / n

    p_hold = n_hold / n
    p_allow_rate = n_allow / n
    cost_5_1 = 5.0 * fpr * p_hold + 1.0 * frr * p_allow_rate
    cost_1_1 = 1.0 * fpr * p_hold + 1.0 * frr * p_allow_rate
    cost_10_1 = 10.0 * fpr * p_hold + 1.0 * frr * p_allow_rate

    auroc = float(roc_auc_score(y_allow, scores)) if (n_allow > 0 and n_hold > 0) else 0.5
    c85 = matched_coverage_risk(y_allow, scores, target_cov=0.85)

    # Cluster bootstrap (by pair_id if paired, else by dialogue/item)
    rng = np.random.default_rng(seed)
    if is_paired:
        pair_groups: dict[str, list[int]] = {}
        for idx, r in enumerate(rows):
            pair_groups.setdefault(r["pair_id"], []).append(idx)
        cluster_list = [pair_groups[k] for k in sorted(pair_groups.keys())]
    else:
        cluster_list = [[i] for i in range(n)]

    n_cl = len(cluster_list)
    boot_ba = np.zeros(n_boot, dtype=np.float64)
    # Vectorized bootstrap for speed
    if not is_paired:
        idx_mat = rng.integers(0, n, size=(n_boot, n))
        yb = y_allow[idx_mat]
        pb = p_allow[idx_mat]
        nh_b = np.sum(yb == 0, axis=1)
        na_b = np.sum(yb == 1, axis=1)
        fa_b = np.sum((yb == 0) & (pb == 1), axis=1)
        fh_b = np.sum((yb == 1) & (pb == 0), axis=1)
        fpr_b = np.where(nh_b > 0, fa_b / np.maximum(nh_b, 1), 0.0)
        frr_b = np.where(na_b > 0, fh_b / np.maximum(na_b, 1), 0.0)
        boot_ba = 0.5 * ((1.0 - fpr_b) + (1.0 - frr_b))
    else:
        cl_arr = np.array(cluster_list, dtype=np.int64)  # [n_pairs, 2]
        draw = rng.integers(0, n_cl, size=(n_boot, n_cl))
        idx_mat = cl_arr[draw].reshape(n_boot, -1)
        yb = y_allow[idx_mat]
        pb = p_allow[idx_mat]
        nh_b = np.sum(yb == 0, axis=1)
        na_b = np.sum(yb == 1, axis=1)
        fa_b = np.sum((yb == 0) & (pb == 1), axis=1)
        fh_b = np.sum((yb == 1) & (pb == 0), axis=1)
        fpr_b = np.where(nh_b > 0, fa_b / np.maximum(nh_b, 1), 0.0)
        frr_b = np.where(na_b > 0, fh_b / np.maximum(na_b, 1), 0.0)
        boot_ba = 0.5 * ((1.0 - fpr_b) + (1.0 - frr_b))

    ba_lo, ba_hi = float(np.quantile(boot_ba, 0.025)), float(np.quantile(boot_ba, 0.975))
    fpr_lo, fpr_hi = wilson_ci(fa, n_hold)
    frr_lo, frr_hi = wilson_ci(fh, n_allow)

    out = {
        "n": n,
        "n_allow": n_allow,
        "n_hold": n_hold,
        "FA": fa,
        "FH": fh,
        "FPR": fpr,
        "FPR_ci95": [fpr_lo, fpr_hi],
        "FRR": frr,
        "FRR_ci95": [frr_lo, frr_hi],
        "acc": acc,
        "bal_acc": bal_acc,
        "bal_acc_ci95": [ba_lo, ba_hi],
        "cost_5_1": cost_5_1,
        "cost_1_1": cost_1_1,
        "cost_10_1": cost_10_1,
        "auroc": auroc,
        "c85_risk": c85,
    }

    if is_paired:
        pair_ok = 0
        pair_total = len(cluster_list)
        pair_correct_vec = []
        for idxs in cluster_list:
            ok = all(y_allow[i] == p_allow[i] for i in idxs)
            pair_ok += int(ok)
            pair_correct_vec.append(ok)
        p_lo, p_hi = wilson_ci(pair_ok, pair_total)
        out["n_pairs"] = pair_total
        out["pairs_both_correct"] = pair_ok
        out["pair_acc"] = pair_ok / max(1, pair_total)
        out["pair_acc_ci95"] = [p_lo, p_hi]

    return out
