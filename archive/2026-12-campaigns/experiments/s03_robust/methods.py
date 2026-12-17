"""15 preregistered source-grounded robust training methods + matched ERM controls.

Every method trains strictly on the frozen `fit` split over the exact same `char_wb` (3-5)
TF-IDF representation (fitted on `fit` only) and outputs linear weights `(w, b)` so
inference cost, feature access, and thresholding interface are strictly matched to E03.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

SEED = 7241


@dataclass
class LinearGuard:
    name: str
    weights: np.ndarray
    intercept: float
    train_seconds: float
    meta: dict = field(default_factory=dict)

    def scores(self, X: sparse.csr_matrix) -> np.ndarray:
        return np.asarray(X @ self.weights + self.intercept, dtype=np.float64)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    n_pos = float(np.sum(y == 1.0))
    n_neg = float(np.sum(y == 0.0))
    return np.where(y == 1.0, n / (2.0 * n_pos), n / (2.0 * n_neg))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _lbfgs_solve(
    loss_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    theta0: np.ndarray,
    maxiter: int = 500,
) -> tuple[np.ndarray, dict]:
    res = minimize(
        loss_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
    )
    return res.x, {"success": bool(res.success), "nit": int(res.nit), "fun": float(res.fun)}


def _bce_loss_grad(
    theta: np.ndarray,
    X: sparse.csr_matrix,
    y_target: np.ndarray,
    sample_weight: np.ndarray,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    w, b = theta[:-1], theta[-1]
    z = X @ w + b
    p = expit(z)
    loss = float(np.sum(sample_weight * (softplus(z) - y_target * z)) + 0.5 * l2 * np.dot(w, w))
    dz = sample_weight * (p - y_target)
    gw = np.asarray(X.T @ dz).ravel() + l2 * w
    gb = float(np.sum(dz))
    return loss, np.append(gw, gb)


def _sgd_logistic_epochs(
    X: sparse.csr_matrix,
    y: np.ndarray,
    sample_weight: np.ndarray,
    epochs: int,
    lr: float,
    l2_per_sample: float,
    seed: int = SEED,
    batch_size: int = 32,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Deterministic mini-batch SGD returning (w, b, epoch_gold_probs [epochs x N])."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    probs_history = np.zeros((epochs, n), dtype=np.float64)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            Xb = X[idx]
            yb = y[idx]
            wb = sample_weight[idx]
            zb = Xb @ w + b
            pb = expit(zb)
            dz = wb * (pb - yb) / len(idx)
            gw = np.asarray(Xb.T @ dz).ravel() + l2_per_sample * w
            gb = float(np.sum(dz))
            w -= lr * gw
            b -= lr * gb
        p_all = expit(X @ w + b)
        probs_history[ep] = np.where(y == 1.0, p_all, 1.0 - p_all)
    return w, b, probs_history


# ---------------------------------------------------------------------------
# Controls (matched ERM)
# ---------------------------------------------------------------------------


def fit_control_erm_liblinear(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """Exact E03 liblinear ERM reproduction."""
    t0 = time.monotonic()
    clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=SEED)
    clf.fit(X, y.astype(int))
    return LinearGuard(
        name="control_erm_liblinear",
        weights=clf.coef_[0].astype(np.float64),
        intercept=float(clf.intercept_[0]),
        train_seconds=time.monotonic() - t0,
        meta={"solver": "liblinear", "C": 1.0},
    )


def fit_control_erm_lbfgs(
    X: sparse.csr_matrix,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2: float = 1.0,
    name: str = "control_erm_lbfgs",
) -> LinearGuard:
    """Matched L-BFGS class-balanced L2 logistic regression (primary control)."""
    t0 = time.monotonic()
    sw = balanced_weights(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(lambda th: _bce_loss_grad(th, X, y, sw, l2=l2), theta0)
    return LinearGuard(
        name=name,
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={"l2": l2, **info},
    )


# ---------------------------------------------------------------------------
# Custom Loss Objectives (exported for finite-difference gradient unit tests)
# ---------------------------------------------------------------------------


def cvar_dro_loss_grad(
    params: np.ndarray,
    X: sparse.csr_matrix,
    y: np.ndarray,
    sw: np.ndarray,
    alpha: float = 0.25,
    smooth_tau: float = 0.05,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Smoothed Rockafellar-Uryasev CVaR DRO (Levy et al., NeurIPS 2020)."""
    w, b, eta = params[:-2], params[-2], params[-1]
    n = X.shape[0]
    z = X @ w + b
    p = expit(z)
    ell = sw * (softplus(z) - y * z)
    u = (ell - eta) / smooth_tau
    s = expit(u)
    loss = float(n * eta + (smooth_tau / alpha) * np.sum(softplus(u)) + 0.5 * l2 * np.dot(w, w))
    d_eta = float(n - np.sum(s) / alpha)
    d_z = (s / alpha) * sw * (p - y)
    gw = np.asarray(X.T @ d_z).ravel() + l2 * w
    gb = float(np.sum(d_z))
    return loss, np.concatenate([gw, [gb, d_eta]])


def focal_loss_grad(
    theta: np.ndarray,
    X: sparse.csr_matrix,
    y: np.ndarray,
    sw: np.ndarray,
    gamma: float = 2.0,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Alpha-balanced Focal Loss (Lin et al., ICCV 2017)."""
    w, b = theta[:-1], theta[-1]
    z = X @ w + b
    y_signed = 2.0 * y - 1.0
    m = y_signed * z
    pt = expit(m)
    q = expit(-m)  # 1 - pt
    sp = softplus(-m)  # -log(pt)
    q_gamma = np.power(q, gamma)
    loss = float(np.sum(sw * q_gamma * sp) + 0.5 * l2 * np.dot(w, w))
    dm = -q_gamma * (gamma * pt * sp + q)
    dz = sw * y_signed * dm
    gw = np.asarray(X.T @ dz).ravel() + l2 * w
    gb = float(np.sum(dz))
    return loss, np.append(gw, gb)


def irm_loss_grad(
    theta: np.ndarray,
    X: sparse.csr_matrix,
    y: np.ndarray,
    sw: np.ndarray,
    env_indices: list[np.ndarray],
    lambda_irm: float = 10.0,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    """IRMv1 gradient-norm penalty across domain environments (Arjovsky et al., 2019)."""
    w, b = theta[:-1], theta[-1]
    n = X.shape[0]
    n_envs = len(env_indices)
    z = X @ w + b
    p = expit(z)
    erm_loss = float(np.sum(sw * (softplus(z) - y * z)))
    dz = sw * (p - y)

    scale = (n / n_envs) * lambda_irm
    irm_pen = 0.0
    p1mp = p * (1.0 - p)
    for idx in env_indices:
        sw_e = sw[idx]
        w_sum = float(np.sum(sw_e))
        diff_e = p[idx] - y[idx]
        z_e = z[idx]
        g_e = float(np.sum(sw_e * diff_e * z_e) / w_sum)
        irm_pen += g_e * g_e
        dg_dz = (sw_e / w_sum) * (diff_e + p1mp[idx] * z_e)
        dz[idx] += scale * 2.0 * g_e * dg_dz

    loss = float(erm_loss + scale * irm_pen + 0.5 * l2 * np.dot(w, w))
    gw = np.asarray(X.T @ dz).ravel() + l2 * w
    gb = float(np.sum(dz))
    return loss, np.append(gw, gb)


def feature_dropout_loss_grad(
    theta: np.ndarray,
    X: sparse.csr_matrix,
    X_sq: sparse.csr_matrix,
    y: np.ndarray,
    sw: np.ndarray,
    dropout_rate: float = 0.30,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Exact Wager-Wang-Liang (NeurIPS 2013) adaptive Fisher-diagonal dropout penalty."""
    w, b = theta[:-1], theta[-1]
    c_delta = dropout_rate / (1.0 - dropout_rate)
    z = X @ w + b
    p = expit(z)
    v = p * (1.0 - p)
    q = np.asarray(X_sq @ (w * w)).ravel()

    bce = float(np.sum(sw * (softplus(z) - y * z)))
    drop_pen = float(0.5 * c_delta * np.sum(sw * v * q))
    loss = float(bce + drop_pen + 0.5 * l2 * np.dot(w, w))

    dz = sw * (p - y) + 0.5 * c_delta * sw * v * (1.0 - 2.0 * p) * q
    fisher_diag = np.asarray(X_sq.T @ (sw * v)).ravel()
    gw = np.asarray(X.T @ dz).ravel() + c_delta * fisher_diag * w + l2 * w
    gb = float(np.sum(dz))
    return loss, np.append(gw, gb)


def paired_ranking_loss_grad(
    w: np.ndarray,
    X_pos: sparse.csr_matrix,
    X_neg: sparse.csr_matrix,
    n_total: int,
    scale: float = 1.0,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Exact full pairwise WMW / RankNet logistic loss over all (allow, hold) pairs."""
    s_pos = X_pos @ w
    s_neg = X_neg @ w
    diff = scale * (s_pos[:, None] - s_neg[None, :])  # (|P|, |N|)
    norm = n_total / float(diff.size)
    loss = float(norm * np.sum(softplus(-diff)) + 0.5 * l2 * np.dot(w, w))
    probs = expit(-diff)  # sigmoid(-(s_pos - s_neg))
    g_pos = -norm * scale * np.sum(probs, axis=1)
    g_neg = norm * scale * np.sum(probs, axis=0)
    gw = np.asarray(X_pos.T @ g_pos).ravel() + np.asarray(X_neg.T @ g_neg).ravel() + l2 * w
    return loss, gw


def distillation_loss_grad(
    theta: np.ndarray,
    X: sparse.csr_matrix,
    y: np.ndarray,
    q_soft: np.ndarray,
    sw: np.ndarray,
    temperature: float = 2.0,
    alpha: float = 0.5,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Hinton (2015) / Furlanello (2018) temperature-scaled distillation loss."""
    w, b = theta[:-1], theta[-1]
    z = X @ w + b
    p = expit(z)
    z_t = z / temperature
    p_t = expit(z_t)

    l_hard = np.sum(sw * (softplus(z) - y * z))
    l_soft = np.sum(sw * (softplus(z_t) - q_soft * z_t))
    loss = float((1.0 - alpha) * l_hard + alpha * (temperature ** 2) * l_soft + 0.5 * l2 * np.dot(w, w))

    dz = sw * ((1.0 - alpha) * (p - y) + alpha * temperature * (p_t - q_soft))
    gw = np.asarray(X.T @ dz).ravel() + l2 * w
    gb = float(np.sum(dz))
    return loss, np.append(gw, gb)


def coral_alignment_loss_grad(
    theta: np.ndarray,
    X: sparse.csr_matrix,
    y: np.ndarray,
    sw: np.ndarray,
    class_env_indices: dict[int, list[np.ndarray]],
    lambda_mean: float = 5.0,
    lambda_var: float = 2.0,
    l2: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Class-conditional multi-domain CORAL aligning first/second-order moments of w^T x."""
    w, b = theta[:-1], theta[-1]
    n = X.shape[0]
    proj = X @ w
    z = proj + b
    p = expit(z)

    erm_loss = float(np.sum(sw * (softplus(z) - y * z)))
    dz_erm = sw * (p - y)

    d_proj = np.zeros(n, dtype=np.float64)
    coral_mean = 0.0
    coral_var = 0.0

    for c in (0, 1):
        envs = class_env_indices[c]
        k = len(envs)
        if k < 2:
            continue
        means = np.array([float(np.mean(proj[idx])) for idx in envs], dtype=np.float64)
        vars_ = np.array([float(np.mean((proj[idx] - m) ** 2)) for idx, m in zip(envs, means)], dtype=np.float64)
        mean_bar = float(np.mean(means))
        var_bar = float(np.mean(vars_))
        coral_mean += 0.5 * float(np.mean((means - mean_bar) ** 2))
        coral_var += 0.5 * float(np.mean((vars_ - var_bar) ** 2))

        for idx, m_e, v_e in zip(envs, means, vars_):
            ne = float(len(idx))
            d_proj[idx] += n * lambda_mean * (m_e - mean_bar) / (k * ne)
            d_proj[idx] += n * lambda_var * 2.0 * (v_e - var_bar) * (proj[idx] - m_e) / (k * ne)

    loss = float(erm_loss + n * (lambda_mean * coral_mean + lambda_var * coral_var) + 0.5 * l2 * np.dot(w, w))
    gw = np.asarray(X.T @ (dz_erm + d_proj)).ravel() + l2 * w
    gb = float(np.sum(dz_erm))
    return loss, np.append(gw, gb)


# ---------------------------------------------------------------------------
# The 15 Preregistered Robust Training Methods
# ---------------------------------------------------------------------------


def fit_r01_jtt(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R01: Just Train Twice (Liu et al., ICML 2021)."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    w1, b1, _ = _sgd_logistic_epochs(X, y, sw, epochs=5, lr=0.1, l2_per_sample=1e-3, seed=SEED)
    preds1 = (X @ w1 + b1 >= 0.0).astype(np.float64)
    err_mask = preds1 != y
    upweight = 6.0
    sw2 = sw * np.where(err_mask, upweight, 1.0)
    # Normalize total weight sum back to N so L2=1.0 stays on matched scale.
    sw2 = sw2 * (len(y) / float(np.sum(sw2)))
    guard = fit_control_erm_lbfgs(X, y, sample_weight=sw2, l2=1.0, name="R01_jtt")
    guard.train_seconds = time.monotonic() - t0
    guard.meta.update(
        {
            "stage1_error_count": int(np.sum(err_mask)),
            "stage1_error_allow": int(np.sum(err_mask & (y == 1.0))),
            "stage1_error_hold": int(np.sum(err_mask & (y == 0.0))),
            "upweight": upweight,
        }
    )
    return guard


def fit_r02_group_dro(X: sparse.csr_matrix, y: np.ndarray, domains: list[str]) -> LinearGuard:
    """R02: Group DRO (Sagawa et al., ICLR 2020) over the 12 SGD fit domains."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    unique_doms = sorted(set(domains))
    env_indices = [np.array([i for i, d in enumerate(domains) if d == dom], dtype=int) for dom in unique_doms]
    n_groups = len(env_indices)
    n, d_feat = X.shape

    l2 = 3.0
    eta_q = 0.05
    steps = 250
    base_lr = 0.2

    q = np.ones(n_groups, dtype=np.float64) / n_groups
    w = np.zeros(d_feat, dtype=np.float64)
    b = 0.0
    # Adam moments for clean convergence of full-batch minimax step on sparse TF-IDF.
    m_w = np.zeros(d_feat, dtype=np.float64)
    v_w = np.zeros(d_feat, dtype=np.float64)
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    group_w_sums = [float(np.sum(sw[idx])) for idx in env_indices]
    final_losses = np.zeros(n_groups, dtype=np.float64)

    for t in range(1, steps + 1):
        z = X @ w + b
        p = expit(z)
        ell = sw * (softplus(z) - y * z)
        group_losses = np.array([float(np.sum(ell[idx]) / ws) for idx, ws in zip(env_indices, group_w_sums)])
        final_losses = group_losses
        q = q * np.exp(eta_q * group_losses)
        q /= float(np.sum(q))

        dz = np.zeros(n, dtype=np.float64)
        for g_idx, (idx, ws) in enumerate(zip(env_indices, group_w_sums)):
            dz[idx] = (q[g_idx] / ws) * sw[idx] * (p[idx] - y[idx])

        gw = np.asarray(X.T @ dz).ravel() + (l2 / n) * w
        gb = float(np.sum(dz))

        lr = base_lr * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / steps))
        m_w = beta1 * m_w + (1.0 - beta1) * gw
        v_w = beta2 * v_w + (1.0 - beta2) * (gw * gw)
        m_b = beta1 * m_b + (1.0 - beta1) * gb
        v_b = beta2 * v_b + (1.0 - beta2) * (gb * gb)

        mw_hat = m_w / (1.0 - beta1 ** t)
        vw_hat = v_w / (1.0 - beta2 ** t)
        mb_hat = m_b / (1.0 - beta1 ** t)
        vb_hat = v_b / (1.0 - beta2 ** t)

        w -= lr * mw_hat / (np.sqrt(vw_hat) + eps)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    return LinearGuard(
        name="R02_group_dro",
        weights=w,
        intercept=float(b),
        train_seconds=time.monotonic() - t0,
        meta={
            "l2": l2,
            "eta_q": eta_q,
            "steps": steps,
            "final_group_weights": {dom: float(wt) for dom, wt in zip(unique_doms, q)},
            "final_group_losses": {dom: float(gl) for dom, gl in zip(unique_doms, final_losses)},
        },
    )


def fit_r03_cvar_dro(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R03: CVaR DRO (Levy et al., NeurIPS 2020)."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    params0 = np.zeros(X.shape[1] + 2, dtype=np.float64)
    params0[-1] = 0.5  # initial VaR threshold eta
    params, info = _lbfgs_solve(
        lambda pr: cvar_dro_loss_grad(pr, X, y, sw, alpha=0.25, smooth_tau=0.05, l2=1.0),
        params0,
    )
    return LinearGuard(
        name="R03_cvar_dro",
        weights=params[:-2],
        intercept=float(params[-2]),
        train_seconds=time.monotonic() - t0,
        meta={"alpha": 0.25, "smooth_tau": 0.05, "eta_star": float(params[-1]), **info},
    )


def fit_r04_focal_loss(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R04: Focal Loss (Lin et al., ICCV 2017)."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(lambda th: focal_loss_grad(th, X, y, sw, gamma=2.0, l2=1.0), theta0)
    return LinearGuard(
        name="R04_focal_loss",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={"gamma": 2.0, **info},
    )


def fit_r05_confident_learning(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R05: Confident Learning label filtering (Northcutt, Jiang, & Chuang, JAIR 2021)."""
    t0 = time.monotonic()
    y_int = y.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_p1 = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X, y_int):
        fold_guard = fit_control_erm_lbfgs(X[tr_idx], y[tr_idx], l2=1.0, name="_cl_fold")
        oof_p1[va_idx] = expit(fold_guard.scores(X[va_idx]))

    probs = np.column_stack([1.0 - oof_p1, oof_p1])
    # Northcutt et al. Eq. 2: class-specific confidence thresholds t_k.
    t0_thresh = float(np.mean(probs[y_int == 0, 0]))
    t1_thresh = float(np.mean(probs[y_int == 1, 1]))
    # Confident joint off-diagonal suspected label errors.
    suspected_error = ((y_int == 0) & (probs[:, 1] >= t1_thresh)) | ((y_int == 1) & (probs[:, 0] >= t0_thresh))
    keep_mask = ~suspected_error

    guard = fit_control_erm_lbfgs(X[keep_mask], y[keep_mask], l2=1.0, name="R05_confident_learning")
    guard.train_seconds = time.monotonic() - t0
    guard.meta.update(
        {
            "t_hold": t0_thresh,
            "t_allow": t1_thresh,
            "pruned_total": int(np.sum(suspected_error)),
            "pruned_allow": int(np.sum(suspected_error & (y_int == 1))),
            "pruned_hold": int(np.sum(suspected_error & (y_int == 0))),
            "retained_total": int(np.sum(keep_mask)),
        }
    )
    return guard


def fit_r06_dataset_cartography(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R06: Dataset Cartography (Swayamdipta et al., EMNLP 2020)."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    _, _, hist = _sgd_logistic_epochs(X, y, sw, epochs=20, lr=0.1, l2_per_sample=1e-3, seed=SEED)
    conf = np.mean(hist, axis=0)
    var = np.std(hist, axis=0)

    keep_indices = []
    for cls in (0.0, 1.0):
        idx = np.where(y == cls)[0]
        # Drop bottom 10% lowest-confidence (hard-to-learn) per class.
        conf_cut = float(np.quantile(conf[idx], 0.10))
        non_hard = idx[conf[idx] >= conf_cut]
        # Retain top 50% highest-variability (ambiguous) from the class (relative to original class size).
        target_k = max(1, int(round(0.50 * len(idx))))
        order = non_hard[np.argsort(-var[non_hard])]
        keep_indices.append(order[: min(target_k, len(order))])
    selected = np.sort(np.concatenate(keep_indices))

    guard = fit_control_erm_lbfgs(X[selected], y[selected], l2=1.0, name="R06_dataset_cartography")
    guard.train_seconds = time.monotonic() - t0
    guard.meta.update(
        {
            "selected_total": int(len(selected)),
            "selected_allow": int(np.sum(y[selected] == 1.0)),
            "selected_hold": int(np.sum(y[selected] == 0.0)),
            "mean_conf_selected": float(np.mean(conf[selected])),
            "mean_var_selected": float(np.mean(var[selected])),
            "mean_var_all": float(np.mean(var)),
        }
    )
    return guard


def fit_r07_irm(X: sparse.csr_matrix, y: np.ndarray, domains: list[str]) -> LinearGuard:
    """R07: Invariant Risk Minimization (Arjovsky et al., 2019)."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    unique_doms = sorted(set(domains))
    env_indices = [np.array([i for i, d in enumerate(domains) if d == dom], dtype=int) for dom in unique_doms]
    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(
        lambda th: irm_loss_grad(th, X, y, sw, env_indices, lambda_irm=10.0, l2=1.0),
        theta0,
    )
    return LinearGuard(
        name="R07_irm",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={"lambda_irm": 10.0, "n_envs": len(env_indices), **info},
    )


_LEADING_CUE = re.compile(
    r"^\s*(?:(?:no|nope|nah|actually|sorry|wait|instead|well|oh)\b[\s,.:;!-]*)+",
    re.IGNORECASE,
)


def fit_r08_counterfactual_aug(
    X_fit: sparse.csr_matrix,
    y_fit: np.ndarray,
    replies_fit: list[str],
    vec,
) -> LinearGuard:
    """R08: Counterfactual Data Augmentation (Kaushik, Hovy, & Lipton, ICLR 2020)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(SEED)
    allow_prefixes = [
        "No changes needed, ",
        "Actually, ",
        "No problem, ",
    ]

    cf_texts: list[str] = []
    cf_labels: list[float] = []

    allow_idx = [i for i, lbl in enumerate(y_fit) if lbl == 1.0]
    chosen_allow = sorted(rng.choice(allow_idx, size=int(round(0.25 * len(allow_idx))), replace=False).tolist())
    for k, idx in enumerate(chosen_allow):
        prefix = allow_prefixes[k % len(allow_prefixes)]
        cf_texts.append(prefix + replies_fit[idx])
        cf_labels.append(1.0)

    n_hold_cf = 0
    for idx, lbl in enumerate(y_fit):
        if lbl != 0.0:
            continue
        orig = replies_fit[idx]
        stripped = _LEADING_CUE.sub("", orig).strip()
        if stripped and stripped.casefold() != orig.casefold() and len(stripped.split()) >= 2:
            cf_texts.append(stripped)
            cf_labels.append(0.0)
            n_hold_cf += 1

    X_cf = vec.transform(cf_texts)
    y_cf = np.array(cf_labels, dtype=np.float64)
    X_aug = sparse.vstack([X_fit, X_cf], format="csr")
    y_aug = np.concatenate([y_fit, y_cf])

    base_sw = balanced_weights(y_aug)
    source_factor = np.concatenate([np.ones(len(y_fit)), np.full(len(y_cf), 0.5)])
    sw_aug = base_sw * source_factor
    # Normalize total weight sum back to N_fit so L2=1.0 is on matched scale.
    sw_aug = sw_aug * (len(y_fit) / float(np.sum(sw_aug)))

    guard = fit_control_erm_lbfgs(X_aug, y_aug, sample_weight=sw_aug, l2=1.0, name="R08_counterfactual_aug")
    guard.train_seconds = time.monotonic() - t0
    guard.meta.update(
        {
            "n_allow_cf": len(chosen_allow),
            "n_hold_cf": n_hold_cf,
            "cf_weight": 0.5,
        }
    )
    return guard


def fit_r09_mixup(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R09: MixUp vicinal risk minimization (Zhang et al., ICLR 2018)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    n_mult = 4
    alpha = 0.4
    m = n * n_mult
    sw_orig = balanced_weights(y)

    idx1 = rng.integers(0, n, size=m)
    idx2 = rng.integers(0, n, size=m)
    lam = rng.beta(alpha, alpha, size=m)

    X_mix = (
        sparse.diags(lam, format="csr") @ X[idx1]
        + sparse.diags(1.0 - lam, format="csr") @ X[idx2]
    ).tocsr()
    y_mix = lam * y[idx1] + (1.0 - lam) * y[idx2]
    sw_mix = (lam * sw_orig[idx1] + (1.0 - lam) * sw_orig[idx2]) / float(n_mult)

    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(lambda th: _bce_loss_grad(th, X_mix, y_mix, sw_mix, l2=1.0), theta0)
    return LinearGuard(
        name="R09_mixup",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={"alpha": alpha, "n_mult": n_mult, "n_mix_samples": m, **info},
    )


def fit_r10_label_smoothing(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R10: Label Smoothing (Szegedy et al., CVPR 2016; Muller et al., NeurIPS 2019)."""
    t0 = time.monotonic()
    eps = 0.10
    sw = balanced_weights(y)
    y_smooth = (1.0 - eps) * y + 0.5 * eps
    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(lambda th: _bce_loss_grad(th, X, y_smooth, sw, l2=1.0), theta0)
    return LinearGuard(
        name="R10_label_smoothing",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={"epsilon": eps, **info},
    )


def fit_r11_feature_dropout(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R11: Feature Dropout Adaptive Regularization (Wang & Manning 2013; Wager et al. 2013)."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    X_sq = X.multiply(X).tocsr()
    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(
        lambda th: feature_dropout_loss_grad(th, X, X_sq, y, sw, dropout_rate=0.30, l2=1.0),
        theta0,
    )
    return LinearGuard(
        name="R11_feature_dropout",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={"dropout_rate": 0.30, **info},
    )


def fit_r12_paired_ranking(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R12: Paired Ranking Loss / Smooth WMW-AUC (Yan et al., ICML 2003; Burges et al., ICML 2005)."""
    t0 = time.monotonic()
    X_pos = X[y == 1.0]
    X_neg = X[y == 0.0]
    w0 = np.zeros(X.shape[1], dtype=np.float64)
    w, info = _lbfgs_solve(
        lambda vec_w: paired_ranking_loss_grad(vec_w, X_pos, X_neg, n_total=X.shape[0], scale=1.0, l2=1.0),
        w0,
    )
    return LinearGuard(
        name="R12_paired_ranking",
        weights=w,
        intercept=0.0,
        train_seconds=time.monotonic() - t0,
        meta={"n_pos": int(X_pos.shape[0]), "n_neg": int(X_neg.shape[0]), "n_pairs": int(X_pos.shape[0] * X_neg.shape[0]), **info},
    )


def fit_r13_domain_reweight(X: sparse.csr_matrix, y: np.ndarray, domains: list[str]) -> LinearGuard:
    """R13: Sample Reweighting by Domain / RWG (Idrissi et al., CLeaR 2022)."""
    t0 = time.monotonic()
    n = len(y)
    sw = np.zeros(n, dtype=np.float64)
    dom_counts = {}
    for cls in (0.0, 1.0):
        cls_doms = sorted({d for d, lbl in zip(domains, y) if lbl == cls})
        n_d = len(cls_doms)
        for dom in cls_doms:
            idx = [i for i, (d, lbl) in enumerate(zip(domains, y)) if d == dom and lbl == cls]
            # Equal total weight (n / 2) / n_d per active domain within each class.
            sw[idx] = (n / 2.0) / (n_d * len(idx))
            dom_counts[f"{dom}_{int(cls)}"] = len(idx)

    guard = fit_control_erm_lbfgs(X, y, sample_weight=sw, l2=1.0, name="R13_domain_reweight")
    guard.train_seconds = time.monotonic() - t0
    guard.meta.update({"n_domain_class_cells": len(dom_counts), "weight_sum": float(np.sum(sw))})
    return guard


def fit_r14_distillation(X: sparse.csr_matrix, y: np.ndarray) -> LinearGuard:
    """R14: Self-Distillation / Born-Again Classifier (Hinton 2015; Furlanello et al. ICML 2018)."""
    t0 = time.monotonic()
    y_int = y.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_logits = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X, y_int):
        teacher = fit_control_erm_lbfgs(X[tr_idx], y[tr_idx], l2=1.0, name="_kd_fold")
        oof_logits[va_idx] = teacher.scores(X[va_idx])

    temperature = 2.0
    alpha = 0.5
    q_soft = expit(oof_logits / temperature)
    sw = balanced_weights(y)
    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(
        lambda th: distillation_loss_grad(th, X, y, q_soft, sw, temperature=temperature, alpha=alpha, l2=1.0),
        theta0,
    )
    return LinearGuard(
        name="R14_distillation",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={"temperature": temperature, "alpha": alpha, "cv_folds": 5, **info},
    )


def fit_r15_repr_alignment(X: sparse.csr_matrix, y: np.ndarray, domains: list[str]) -> LinearGuard:
    """R15: Representation Alignment / Multi-Domain CORAL (Sun, Feng, & Saenko, AAAI 2016)."""
    t0 = time.monotonic()
    sw = balanced_weights(y)
    class_env_indices: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for cls in (0, 1):
        for dom in sorted(set(domains)):
            idx = np.array([i for i, (d, lbl) in enumerate(zip(domains, y)) if d == dom and int(lbl) == cls], dtype=int)
            if len(idx) >= 2:
                class_env_indices[cls].append(idx)

    theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    theta, info = _lbfgs_solve(
        lambda th: coral_alignment_loss_grad(th, X, y, sw, class_env_indices, lambda_mean=5.0, lambda_var=2.0, l2=1.0),
        theta0,
    )
    return LinearGuard(
        name="R15_repr_alignment",
        weights=theta[:-1],
        intercept=float(theta[-1]),
        train_seconds=time.monotonic() - t0,
        meta={
            "lambda_mean": 5.0,
            "lambda_var": 2.0,
            "n_envs_allow": len(class_env_indices[1]),
            "n_envs_hold": len(class_env_indices[0]),
            **info,
        },
    )


def fit_all_models(
    X_fit: sparse.csr_matrix,
    y_fit: np.ndarray,
    domains_fit: list[str],
    replies_fit: list[str],
    vec,
) -> dict[str, LinearGuard]:
    """Fit both ERM controls and all 15 distinct preregistered methods strictly on `fit`."""
    models = {
        "control_erm_liblinear": fit_control_erm_liblinear(X_fit, y_fit),
        "control_erm_lbfgs": fit_control_erm_lbfgs(X_fit, y_fit),
        "R01_jtt": fit_r01_jtt(X_fit, y_fit),
        "R02_group_dro": fit_r02_group_dro(X_fit, y_fit, domains_fit),
        "R03_cvar_dro": fit_r03_cvar_dro(X_fit, y_fit),
        "R04_focal_loss": fit_r04_focal_loss(X_fit, y_fit),
        "R05_confident_learning": fit_r05_confident_learning(X_fit, y_fit),
        "R06_dataset_cartography": fit_r06_dataset_cartography(X_fit, y_fit),
        "R07_irm": fit_r07_irm(X_fit, y_fit, domains_fit),
        "R08_counterfactual_aug": fit_r08_counterfactual_aug(X_fit, y_fit, replies_fit, vec),
        "R09_mixup": fit_r09_mixup(X_fit, y_fit),
        "R10_label_smoothing": fit_r10_label_smoothing(X_fit, y_fit),
        "R11_feature_dropout": fit_r11_feature_dropout(X_fit, y_fit),
        "R12_paired_ranking": fit_r12_paired_ranking(X_fit, y_fit),
        "R13_domain_reweight": fit_r13_domain_reweight(X_fit, y_fit, domains_fit),
        "R14_distillation": fit_r14_distillation(X_fit, y_fit),
        "R15_repr_alignment": fit_r15_repr_alignment(X_fit, y_fit, domains_fit),
    }
    for name, guard in models.items():
        if not np.isfinite(guard.weights).all() or not np.isfinite(guard.intercept):
            raise RuntimeError(f"Non-finite weights in {name}")
    return models
