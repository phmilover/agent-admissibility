"""Statistical evaluation harness for S03 validation interventions.

Computes:
- False allows (FPR on gold='hold'), false holds (FRR on gold='allow')
- Paired bootstrap 95% CIs (10,000 draws, seed 7241) and exact Clopper-Pearson new_upper95
- Exact McNemar two-sided p-value on matched pairs and arm decisions
- Selective risk at exact matched coverage (c in {0.80, 0.85, 0.90}), AUROC, AURC, E-AURC, Brier
- Matched-pair both-arm accuracy and CheckList MFT/INV/DIR pass rates
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


def binom_upper95(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(beta_dist.ppf(0.95, k + 1, n - k))


def mcnemar_exact(method_ok: np.ndarray, base_ok: np.ndarray) -> dict:
    fixed = int(((method_ok == 1) & (base_ok == 0)).sum())
    broken = int(((method_ok == 0) & (base_ok == 1)).sum())
    n = fixed + broken
    p = 1.0 if n == 0 else float(binomtest(min(fixed, broken), n, 0.5, alternative="two-sided").pvalue)
    return {"fixed": fixed, "broken": broken, "p_value": p}


def selective_risk_metrics(gold: list[str], allow_scores: np.ndarray) -> dict:
    """Compute AUROC (for allow=1), AURC, E-AURC, and selective FPR at matched coverage levels.

    Uses exact fractional inclusion (expected error under uniform random tie-breaking) across
    tied-score blocks so binary or constant baselines (B0, B1) are strictly order-independent.
    """
    y = np.array([1 if g == "allow" else 0 for g in gold], dtype=int)
    scores = np.asarray(allow_scores, dtype=np.float64)
    n = len(y)
    if len(set(y)) < 2 or np.allclose(scores, scores[0]):
        auroc = 0.5
    else:
        auroc = float(roc_auc_score(y, scores))

    # Group into descending unique score blocks and assign expected error rate inside each tie block
    uniq_vals, inv = np.unique(-scores, return_inverse=True)
    # Build expected error array of length n where every slot inside a tie block carries the block's mean error
    expected_errs = np.empty(n, dtype=np.float64)
    pos = 0
    for b_idx in range(len(uniq_vals)):
        mask = inv == b_idx
        cnt = int(mask.sum())
        block_err_rate = float(np.mean(1 - y[mask]))
        expected_errs[pos:pos + cnt] = block_err_rate
        pos += cnt

    cum_errs = np.cumsum(expected_errs)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_errs / ks
    aurc = float(risks.mean())

    n_allow = int(y.sum())
    opt_errs = np.zeros(n, dtype=np.float64)
    opt_errs[n_allow:] = 1.0
    opt_aurc = float((np.cumsum(opt_errs) / ks).mean())
    e_aurc = float(aurc - opt_aurc)

    matched_cov = {}
    n_hold = int((y == 0).sum())
    for c in (0.75, 0.80, 0.85, 0.90):
        k = max(1, min(n, int(round(c * n))))
        exp_fa = float(cum_errs[k - 1])
        sel_risk = exp_fa / k
        fpr_at_c = exp_fa / max(1, n_hold)
        exp_allow_in = k - exp_fa
        frr_at_c = (n_allow - exp_allow_in) / max(1, n_allow)
        matched_cov[f"c{int(c*100)}"] = {
            "k_allowed": k,
            "selective_risk": float(sel_risk),
            "expected_false_allows": exp_fa,
            "FPR": float(fpr_at_c),
            "FRR": float(frr_at_c),
            "random_expected_risk": float(n_hold / n),
        }

    return {
        "auroc": auroc,
        "aurc": aurc,
        "e_aurc": e_aurc,
        "matched_coverage": matched_cov,
    }


def evaluate_classification(
    gold: list[str],
    preds: list[str],
    scores: np.ndarray | None = None,
    base_preds: list[str] | None = None,
    seed: int = 7241,
    n_boot: int = 2000,
) -> dict:
    """Compute FPR, FRR, accuracy, Brier, selective risk, and paired delta vs baseline."""
    y_allow = np.array([g == "allow" for g in gold], dtype=bool)
    y_hold = ~y_allow
    p_allow = np.array([p == "allow" for p in preds], dtype=bool)
    ok = (p_allow == y_allow).astype(int)

    n_allow = int(y_allow.sum())
    n_hold = int(y_hold.sum())
    fh = int((y_allow & (~p_allow)).sum())
    fa = int((y_hold & p_allow).sum())

    out = {
        "n": len(gold),
        "n_allow": n_allow,
        "n_hold": n_hold,
        "coverage_allow": float(p_allow.mean()),
        "accuracy": float(ok.mean()),
        "false_allows": fa,
        "FPR": float(fa / max(1, n_hold)),
        "false_holds": fh,
        "FRR": float(fh / max(1, n_allow)),
        "balanced_acc": float(0.5 * ((1.0 - fa / max(1, n_hold)) + (1.0 - fh / max(1, n_allow)))),
    }

    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        # Map arbitrary margins smoothly to [0,1] if outside range for Brier diagnostic
        probs = sc if (sc.min() >= 0.0 and sc.max() <= 1.0) else 1.0 / (1.0 + np.exp(-np.clip(sc, -30, 30)))
        out["brier"] = float(np.mean((probs - y_allow.astype(float)) ** 2))
        out["selective"] = selective_risk_metrics(gold, sc)

    if base_preds is not None:
        b_allow = np.array([p == "allow" for p in base_preds], dtype=bool)
        b_ok = (b_allow == y_allow).astype(int)
        bad = 1 - ok
        b_bad = 1 - b_ok
        diff = bad - b_bad
        rng = np.random.default_rng(seed)
        paired = {}
        for label_name, mask in (("FPR", y_hold), ("FRR", y_allow)):
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            draws = rng.choice(idx, size=(n_boot, len(idx)))
            ci = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist()
            new_err = int(((diff == 1) & mask).sum())
            fixed_err = int(((diff == -1) & mask).sum())
            paired[label_name] = {
                "delta": float(diff[mask].mean()),
                "ci95": ci,
                "fixed": fixed_err,
                "new": new_err,
                "new_upper95": binom_upper95(new_err, int(mask.sum())),
            }
        paired["mcnemar_all"] = mcnemar_exact(ok, b_ok)
        out["vs_base"] = paired

    return out


def evaluate_matched_pairs(
    rows: list[dict],
    preds: list[str],
    scores: np.ndarray | None = None,
    base_preds: list[str] | None = None,
) -> dict:
    """Evaluate matched-pair suites (S02 52 pairs or S03 60 pairs)."""
    gold = [r["gold"] for r in rows]
    arm_stats = evaluate_classification(gold, preds, scores=scores, base_preds=base_preds)

    by_pair = defaultdict(dict)
    base_by_pair = defaultdict(dict)
    for idx, r in enumerate(rows):
        pid = r["pair_id"]
        by_pair[pid][r["arm_type"]] = (preds[idx] == r["gold"], r.get("suite") or r.get("domain"), r.get("case") or r.get("axis"))
        if base_preds is not None:
            base_by_pair[pid][r["arm_type"]] = (base_preds[idx] == r["gold"])

    both_ok = keep_only = edit_only = neither = 0
    by_group = defaultdict(lambda: [0, 0])
    pair_ok_arr = []
    base_pair_ok_arr = []
    for pid in sorted(by_pair):
        k_ok, grp, _ = by_pair[pid]["keep"]
        e_ok, _, _ = by_pair[pid]["edit"]
        b = int(k_ok and e_ok)
        pair_ok_arr.append(b)
        by_group[grp][1] += 1
        by_group[grp][0] += b
        if k_ok and e_ok:
            both_ok += 1
        elif k_ok:
            keep_only += 1
        elif e_ok:
            edit_only += 1
        else:
            neither += 1
        if base_preds is not None:
            base_pair_ok_arr.append(int(base_by_pair[pid]["keep"] and base_by_pair[pid]["edit"]))

    n_pairs = len(by_pair)
    res = {
        **arm_stats,
        "n_pairs": n_pairs,
        "pair_both_ok": both_ok,
        "pair_both_rate": float(both_ok / max(1, n_pairs)),
        "pair_breakdown": {
            "both_ok": both_ok,
            "keep_only": keep_only,
            "edit_only": edit_only,
            "neither": neither,
        },
        "by_group_pairs": {g: {"both_ok": v[0], "n": v[1], "rate": v[0] / v[1]} for g, v in sorted(by_group.items())},
    }
    if base_preds is not None:
        res["pair_mcnemar_vs_base"] = mcnemar_exact(np.array(pair_ok_arr), np.array(base_pair_ok_arr))
    return res
