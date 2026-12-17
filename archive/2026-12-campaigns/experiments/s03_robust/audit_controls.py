#!/usr/bin/env python3
"""Post-audit matched controls addressing independent audit aca9829 (quick-demo).

Does NOT alter any frozen preregistered predictions in summary.json or replica_preds/.
Isolates regularization, class-prior drift, tail-weighting, and OOF threshold confounds
for R02_group_dro, R03_cvar_dro, R05_confident_learning, R06_dataset_cartography, and R09_mixup.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data import CHANGE, load_all_splits, vectorizer
from methods import (
    SEED,
    LinearGuard,
    _bce_loss_grad,
    _lbfgs_solve,
    _sgd_logistic_epochs,
    balanced_weights,
    cvar_dro_loss_grad,
    fit_control_erm_lbfgs,
    fit_r02_group_dro,
    fit_r03_cvar_dro,
    fit_r06_dataset_cartography,
    fit_r09_mixup,
)


def fit_r02_gdro_at_l2(X: sparse.csr_matrix, y: np.ndarray, domains: list[str], l2: float) -> LinearGuard:
    """Group DRO with configurable L2 (identical algorithm to fit_r02_group_dro)."""
    sw = balanced_weights(y)
    unique_doms = sorted(set(domains))
    env_indices = [np.array([i for i, d in enumerate(domains) if d == dom], dtype=int) for dom in unique_doms]
    n_groups = len(env_indices)
    n, d_feat = X.shape
    q = np.ones(n_groups, dtype=np.float64) / n_groups
    w = np.zeros(d_feat, dtype=np.float64)
    b = 0.0
    m_w = np.zeros(d_feat, dtype=np.float64)
    v_w = np.zeros(d_feat, dtype=np.float64)
    m_b = v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    group_w_sums = [float(np.sum(sw[idx])) for idx in env_indices]
    for t in range(1, 251):
        z = X @ w + b
        p = expit(z)
        ell = sw * (np.logaddexp(0.0, z) - y * z)
        group_losses = np.array([float(np.sum(ell[idx]) / ws) for idx, ws in zip(env_indices, group_w_sums)])
        q = q * np.exp(0.05 * group_losses)
        q /= float(np.sum(q))
        dz = np.zeros(n, dtype=np.float64)
        for g_idx, (idx, ws) in enumerate(zip(env_indices, group_w_sums)):
            dz[idx] = (q[g_idx] / ws) * sw[idx] * (p[idx] - y[idx])
        gw = np.asarray(X.T @ dz).ravel() + (l2 / n) * w
        gb = float(np.sum(dz))
        lr = 0.2 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / 250))
        m_w = beta1 * m_w + (1.0 - beta1) * gw
        v_w = beta2 * v_w + (1.0 - beta2) * (gw * gw)
        m_b = beta1 * m_b + (1.0 - beta1) * gb
        v_b = beta2 * v_b + (1.0 - beta2) * (gb * gb)
        w -= lr * (m_w / (1.0 - beta1 ** t)) / (np.sqrt(v_w / (1.0 - beta2 ** t)) + eps)
        b -= lr * (m_b / (1.0 - beta1 ** t)) / (np.sqrt(v_b / (1.0 - beta2 ** t)) + eps)
    # Effective class weight share under final simplex q
    eff_allow = sum(float(q[g] * np.sum(sw[idx][y[idx] == 1.0]) / group_w_sums[g]) for g, idx in enumerate(env_indices))
    return LinearGuard(
        name=f"diag_R02_gdro_l2_{l2}",
        weights=w,
        intercept=float(b),
        train_seconds=0.0,
        meta={"l2": l2, "eff_allow_share": round(eff_allow, 4)},
    )


def fit_erm_custom_prior(X: sparse.csr_matrix, y: np.ndarray, allow_share: float, l2: float, name: str) -> LinearGuard:
    n = len(y)
    n_pos = float(np.sum(y == 1.0))
    n_neg = float(np.sum(y == 0.0))
    sw = np.where(y == 1.0, (n * allow_share) / n_pos, (n * (1.0 - allow_share)) / n_neg)
    g = fit_control_erm_lbfgs(X, y, sample_weight=sw, l2=l2, name=name)
    g.meta["allow_share"] = allow_share
    return g


def fit_r09_mixup_exact_balanced(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """Exact convex mix of weighted BCE losses preserving 50.0% / 50.0% class target mass."""
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    m = n * 4
    sw_orig = balanced_weights(y)
    idx1 = rng.integers(0, n, size=m)
    idx2 = rng.integers(0, n, size=m)
    lam = rng.beta(0.4, 0.4, size=m)
    X_mix = (sparse.diags(lam, format="csr") @ X[idx1] + sparse.diags(1.0 - lam, format="csr") @ X[idx2]).tocsr()
    w1 = lam * sw_orig[idx1]
    w2 = (1.0 - lam) * sw_orig[idx2]
    sw_mix = (w1 + w2) / 4.0
    y_mix = (w1 * y[idx1] + w2 * y[idx2]) / (w1 + w2)
    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(lambda th: _bce_loss_grad(th, X_mix, y_mix, sw_mix, l2=1.0), theta0)
    eff_allow = float(np.sum(sw_mix * y_mix) / np.sum(sw_mix))
    return LinearGuard(
        name="diag_R09_mixup_50_50",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=0.0,
        meta={"eff_allow_share": round(eff_allow, 4), **info},
    )


def fit_r03_cvar_unweighted_tail(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """CVaR DRO over UNWEIGHTED per-example BCE losses (Levy et al. 2020 without 7.29x sw inside tail)."""
    sw_ones = np.ones(len(y), dtype=np.float64)
    params0 = np.zeros(X.shape[1] + 2, dtype=np.float64)
    params0[-1] = 0.2
    params, info = _lbfgs_solve(
        lambda pr: cvar_dro_loss_grad(pr, X, y, sw_ones, alpha=0.25, smooth_tau=0.05, l2=1.0),
        params0,
    )
    z = X @ params[:-2] + params[-2]
    ell = np.logaddexp(0.0, z) - y * z
    eta = float(params[-1])
    return LinearGuard(
        name="diag_R03_cvar_unweighted_tail",
        weights=params[:-2],
        intercept=float(params[-2]),
        train_seconds=0.0,
        meta={
            "eta_star": round(eta, 4),
            "frac_hold_above_eta": round(float(np.mean(ell[y == 0.0] >= eta)), 4),
            "frac_allow_above_eta": round(float(np.mean(ell[y == 1.0] >= eta)), 4),
            **info,
        },
    )


def fit_r06_cartography_normN(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """Dataset Cartography with sample weights normalized back to N_fit (1.0x effective L2)."""
    sw = balanced_weights(y)
    _, _, hist = _sgd_logistic_epochs(X, y, sw, epochs=20, lr=0.1, l2_per_sample=1e-3, seed=SEED)
    conf = np.mean(hist, axis=0)
    var = np.std(hist, axis=0)
    keep = []
    for cls in (0.0, 1.0):
        idx = np.where(y == cls)[0]
        non_hard = idx[conf[idx] >= float(np.quantile(conf[idx], 0.10))]
        order = non_hard[np.argsort(-var[non_hard])]
        keep.append(order[: min(max(1, int(round(0.50 * len(idx)))), len(order))])
    sel = np.sort(np.concatenate(keep))
    sw_sel = balanced_weights(y[sel]) * (len(y) / float(len(sel)))
    return fit_control_erm_lbfgs(X[sel], y[sel], sample_weight=sw_sel, l2=1.0, name="diag_R06_cartography_normN")


def eval_guard(guard: LinearGuard, X_cal_allow, X_cal_nc, split_map: dict) -> dict:
    tau1 = float(np.quantile(guard.scores(X_cal_allow), 0.01, method="lower"))
    tau05 = float(np.quantile(guard.scores(X_cal_nc), 0.005, method="lower"))
    out = {"weight_l2_norm": round(float(np.linalg.norm(guard.weights)), 3), "meta": guard.meta}
    for sname, (rows, Xm) in split_map.items():
        sc = guard.scores(Xm)
        sa_fpr = int(sum(bool(s >= tau1) for s, r in zip(sc, rows) if r["gold"] == "hold"))
        sa_frr = int(sum(bool(s < tau1) for s, r in zip(sc, rows) if r["gold"] == "allow"))
        hy_fpr = int(sum(bool(not CHANGE.search(r["reply"]) and s >= tau05) for s, r in zip(sc, rows) if r["gold"] == "hold"))
        hy_frr = int(sum(bool(bool(CHANGE.search(r["reply"])) or s < tau05) for s, r in zip(sc, rows) if r["gold"] == "allow"))
        n_h = sum(r["gold"] == "hold" for r in rows)
        n_a = sum(r["gold"] == "allow" for r in rows)
        out[sname] = {
            "standalone_cal1pct": f"{sa_fpr}/{n_h} FPR, {sa_frr}/{n_a} FRR",
            "hybrid_cal05pct": f"{hy_fpr}/{n_h} FPR, {hy_frr}/{n_a} FRR",
            "sa_fpr": sa_fpr, "sa_frr": sa_frr, "hy_fpr": hy_fpr, "hy_frr": hy_frr,
        }
    return out


def main() -> None:
    splits = load_all_splits(Path("/tmp/admis-e03"), Path("/tmp/admis-sgd-s02"))
    fit, cal = splits["fit"], splits["cal"]
    vec = vectorizer()
    X_fit = vec.fit_transform([r["reply"] for r in fit])
    y_fit = np.array([1.0 if r["gold"] == "allow" else 0.0 for r in fit])
    doms_fit = [r["domain"] for r in fit]

    X_cal_allow = vec.transform([r["reply"] for r in cal if r["gold"] == "allow"])
    X_cal_nc = vec.transform([r["reply"] for r in cal if r["gold"] == "allow" and not CHANGE.search(r["reply"])])
    split_map = {
        k: (splits[k], vec.transform([r["reply"] for r in splits[k]]))
        for k in ("dev_unseen", "dev_service_disjoint", "test_e03b", "test_service_disjoint")
    }

    # Verify R05 OOF errors at 0.5 threshold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y_int = y_fit.astype(int)
    oof_p1 = np.zeros(len(y_fit))
    for tr, va in skf.split(X_fit, y_int):
        fg = fit_control_erm_lbfgs(X_fit[tr], y_fit[tr], l2=1.0)
        oof_p1[va] = expit(fg.scores(X_fit[va]))
    r05_diag = {
        "oof_errors_at_0.5_total": int(np.sum((oof_p1 >= 0.5) != (y_int == 1))),
        "oof_errors_at_0.5_allow": int(np.sum((oof_p1 < 0.5) & (y_int == 1))),
        "oof_errors_at_0.5_hold": int(np.sum((oof_p1 >= 0.5) & (y_int == 0))),
        "max_p_hold_given_allow": round(float(np.max(1.0 - oof_p1[y_int == 1])), 4),
        "max_p_allow_given_hold": round(float(np.max(oof_p1[y_int == 0])), 4),
        "t_hold": round(float(np.mean(1.0 - oof_p1[y_int == 0])), 4),
        "t_allow": round(float(np.mean(oof_p1[y_int == 1])), 4),
    }

    models = [
        fit_control_erm_lbfgs(X_fit, y_fit, l2=1.0, name="ref_control_erm_l2_1.0"),
        fit_control_erm_lbfgs(X_fit, y_fit, l2=3.0, name="diag_control_erm_l2_3.0"),
        fit_erm_custom_prior(X_fit, y_fit, allow_share=0.5586, l2=3.0, name="diag_control_erm_l2_3.0_prior559"),
        fit_r02_group_dro(X_fit, y_fit, doms_fit),
        fit_r02_gdro_at_l2(X_fit, y_fit, doms_fit, l2=1.0),
        fit_r09_mixup(X_fit, y_fit),
        fit_r09_mixup_exact_balanced(X_fit, y_fit),
        fit_erm_custom_prior(X_fit, y_fit, allow_share=0.5800, l2=1.0, name="diag_control_erm_l2_1.0_prior580"),
        fit_r03_cvar_dro(X_fit, y_fit),
        fit_r03_cvar_unweighted_tail(X_fit, y_fit),
        fit_r06_dataset_cartography(X_fit, y_fit),
        fit_r06_cartography_normN(X_fit, y_fit),
    ]

    results = {"r05_oof_diagnostic": r05_diag, "controls": {}}
    for g in models:
        results["controls"][g.name] = eval_guard(g, X_cal_allow, X_cal_nc, split_map)

    out_path = THIS_DIR / "results" / "audit_controls.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("R05 OOF diagnostic:", json.dumps(r05_diag))
    print(f"{'Model':34s} {'||w||':>6s} | {'DevUnseen (SA)':>18s} | {'TestE03b (SA)':>18s} | {'TestSvcDisj (SA)':>18s} | {'TestE03b (HYB)':>18s}")
    for name, d in results["controls"].items():
        print(
            f"{name:34s} {d['weight_l2_norm']:6.2f} | "
            f"{d['dev_unseen']['standalone_cal1pct']:>18s} | "
            f"{d['test_e03b']['standalone_cal1pct']:>18s} | "
            f"{d['test_service_disjoint']['standalone_cal1pct']:>18s} | "
            f"{d['test_e03b']['hybrid_cal05pct']:>18s}"
        )


if __name__ == "__main__":
    main()
