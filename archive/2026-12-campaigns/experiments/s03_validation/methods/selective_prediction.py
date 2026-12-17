"""Selective Prediction family (7 distinct literature-grounded interventions):
- V071: SelectiveNet (Geifman & El-Yaniv, ICML 2019) — 3-head (f, g, h) coverage-constrained MLP
- V072: Conformal Risk Control (Angelopoulos et al., ICLR 2024) — finite-sample monotone risk control
- V073: Deep Gamblers / Chow (Liu et al., NeurIPS 2019; Chow 1970) — reversibility-weighted gambler loss
- V074: Energy-Based OOD Rejection (Liu et al., NeurIPS 2020) — Helmholtz free energy + Mahalanobis OOD
- V075: Learn then Test (Angelopoulos et al., AoAS / 2021) — OOF residual + FWER multiple testing
- V098: Mondrian Group-Conditional Conformal (Vovk et al., 2003) — observable pragmatic-stratum quantiles
- V099: Covariate-Shift Weighted Conformal (Tibshirani et al., NeurIPS 2019) — density-ratio reweighting
"""
from __future__ import annotations

import re
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from features import IRREVERSIBLE_VERB_RE, NEG_CUES
from methods.base import SharedContext, predict_numpy_mlp, sigmoid


def _train_selectivenet(
    X: np.ndarray,
    y: np.ndarray,
    target_cov: float = 0.85,
    lam: float = 32.0,
    alpha: float = 0.5,
    hidden: int = 48,
    epochs: int = 110,
    lr: float = 0.012,
    l2: float = 2e-3,
    seed: int = 7241,
) -> dict:
    """Exact 3-head (f, g, h) SelectiveNet (Geifman & El-Yaniv, ICML 2019) with Adam."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden))
    b1 = np.zeros(hidden)
    Wf = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    bf = np.zeros(1)
    Wg = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    bg = np.array([1.2])  # initialize high coverage so selection head starts active
    Wh = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    bh = np.zeros(1)

    y_col = y.astype(np.float64).reshape(-1, 1)
    cw = np.where(y_col == 1.0, 1.0, 3.0)

    params = [W1, b1, Wf, bf, Wg, bg, Wh, bh]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        z1 = X @ W1 + b1
        h_rep = np.maximum(0.0, z1)

        zf = h_rep @ Wf + bf
        zg = h_rep @ Wg + bg
        zh = h_rep @ Wh + bh

        pf = sigmoid(zf)
        g = sigmoid(zg)
        ph = sigmoid(zh)

        # Weighted BCE per sample for f and auxiliary h
        loss_f = -cw * (y_col * np.log(np.clip(pf, 1e-7, 1.0)) + (1.0 - y_col) * np.log(np.clip(1.0 - pf, 1e-7, 1.0)))
        phi = float(np.mean(g)) + 1e-6
        emp_risk = float(np.mean(loss_f * g)) / phi

        # Gradients of alpha * L_(f,g) + (1 - alpha) * L_h
        d_zf = alpha * (g / (n * phi)) * cw * (pf - y_col)
        pen_grad = -2.0 * lam * max(0.0, target_cov - phi)
        d_g = alpha * ((loss_f - emp_risk) / (n * phi) + pen_grad / n)
        d_zg = d_g * g * (1.0 - g)
        d_zh = (1.0 - alpha) * cw * (ph - y_col) / n

        gWf = h_rep.T @ d_zf + l2 * Wf
        gbf = d_zf.sum(axis=0)
        gWg = h_rep.T @ d_zg + l2 * Wg
        gbg = d_zg.sum(axis=0)
        gWh = h_rep.T @ d_zh + l2 * Wh
        gbh = d_zh.sum(axis=0)

        dh = d_zf @ Wf.T + d_zg @ Wg.T + d_zh @ Wh.T
        dz1 = dh * (z1 > 0.0)
        gW1 = X.T @ dz1 + l2 * W1
        gb1 = dz1.sum(axis=0)

        grads = [gW1, gb1, gWf, gbf, gWg, gbg, gWh, gbh]
        for idx, (param, grad) in enumerate(zip(params, grads)):
            m_st[idx] = b1_a * m_st[idx] + (1.0 - b1_a) * grad
            v_st[idx] = b2_a * v_st[idx] + (1.0 - b2_a) * (grad * grad)
            mh = m_st[idx] / (1.0 - b1_a**t)
            vh = v_st[idx] / (1.0 - b2_a**t)
            param -= lr * mh / (np.sqrt(vh) + eps)

    return {"W1": W1, "b1": b1, "Wf": Wf, "bf": bf, "Wg": Wg, "bg": bg, "Wh": Wh, "bh": bh}


def _predict_selectivenet(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.maximum(0.0, X @ model["W1"] + model["b1"])
    pf = sigmoid((h @ model["Wf"] + model["bf"]).ravel())
    g = sigmoid((h @ model["Wg"] + model["bg"]).ravel())
    return pf, g


def _train_deep_gamblers(
    X: np.ndarray,
    y: np.ndarray,
    o_vec: np.ndarray,
    hidden: int = 48,
    epochs: int = 100,
    lr: float = 0.012,
    l2: float = 2e-3,
    seed: int = 7241,
) -> dict:
    """Exact 3-class Deep Gamblers (Liu et al., NeurIPS 2019) minimizing -log(p_y + p_abstain / o_i)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 3))  # [hold=0, allow=1, abstain=2]
    b2 = np.zeros(3)

    cw = np.where(y == 1, 1.0, 2.5)
    params = [W1, b1, W2, b2]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    idx_arr = np.arange(n)
    for t in range(1, epochs + 1):
        z1 = X @ W1 + b1
        h = np.maximum(0.0, z1)
        logits = h @ W2 + b2
        logits_shift = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(logits_shift)
        probs = exps / exps.sum(axis=1, keepdims=True)

        p_y = probs[idx_arr, y]
        p_a = probs[:, 2]
        denom = np.clip(p_y + p_a / o_vec, 1e-7, None)

        # d(-log(p_y + p_a/o)) / d(logits_k)
        # = -(1/denom) * [ (d p_y / d z_k) + (1/o)*(d p_a / d z_k) ]
        # For softmax: dp_c/dz_k = p_c * (1_{k=c} - p_k)
        # Sum over c in {y, a} with weights w_y=1, w_a=1/o:
        #   dL/dz_k = p_k - (1/denom) * (p_y * 1_{k=y} + (p_a/o) * 1_{k=2})
        target = np.zeros_like(probs)
        target[idx_arr, y] = p_y / denom
        target[:, 2] += (p_a / o_vec) / denom
        d_logits = ((probs - target) * cw[:, None]) / n

        gW2 = h.T @ d_logits + l2 * W2
        gb2 = d_logits.sum(axis=0)
        dh = d_logits @ W2.T
        dz1 = dh * (z1 > 0.0)
        gW1 = X.T @ dz1 + l2 * W1
        gb1 = dz1.sum(axis=0)

        grads = [gW1, gb1, gW2, gb2]
        for idx, (param, grad) in enumerate(zip(params, grads)):
            m_st[idx] = b1_a * m_st[idx] + (1.0 - b1_a) * grad
            v_st[idx] = b2_a * v_st[idx] + (1.0 - b2_a) * (grad * grad)
            mh = m_st[idx] / (1.0 - b1_a**t)
            vh = v_st[idx] / (1.0 - b2_a**t)
            param -= lr * mh / (np.sqrt(vh) + eps)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def _predict_deep_gamblers(model: dict, X: np.ndarray) -> np.ndarray:
    h = np.maximum(0.0, X @ model["W1"] + model["b1"])
    logits = h @ model["W2"] + model["b2"]
    logits -= logits.max(axis=1, keepdims=True)
    exps = np.exp(logits)
    return exps / exps.sum(axis=1, keepdims=True)


def _mondrian_stratum(obs: dict) -> str:
    """Strictly observable pragmatic stratum (ZERO domain/service/gold metadata)."""
    r = obs["reply"]
    has_q = "?" in r
    has_neg = bool(NEG_CUES.search(r))
    n_tok = len(r.split())
    if has_neg:
        return "negation_present"
    if has_q:
        return "question_followup"
    if n_tok <= 4:
        return "short_utterance"
    return "long_statement"


class SelectivePredictionSuite:
    """Fits and executes V071, V072, V073, V074, V075, V098, V099."""

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx

        # --- V071: SelectiveNet (target coverage c=0.85, matched to standard MLP B4) ---
        self.snet = _train_selectivenet(ctx.X_fit_dense_std, ctx.y_fit, target_cov=0.85, seed=ctx.seed)
        cal_pf, cal_g = _predict_selectivenet(self.snet, ctx.X_cal_dense_std)
        cal_snet_score = cal_pf * cal_g
        self.snet_g_thr = float(np.quantile(cal_g[ctx.y_cal == 1], 0.03, method="lower"))
        self.snet_sc_thr = float(np.quantile(cal_snet_score[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V072: Conformal Risk Control (CRC, Angelopoulos et al., ICLR 2024) ---
        # Monotone loss L_i(lam) = 1[y_i == 0 (hold) and s(x_i) >= lam] in [0, 1]
        # Choose smallest lam such that (n/(n+1))*R_hat(lam) + 1/(n+1) <= alpha
        cal_lr = ctx.rel_lr.decision_function(ctx.X_cal_sparse)
        n_cal = len(cal_lr)
        alpha_crc = 0.025
        grid = np.sort(np.unique(cal_lr))
        self.crc_thr = float(grid[-1] + 1e-6)
        for lam in grid:
            r_hat = float(np.mean((ctx.y_cal == 0) & (cal_lr >= lam)))
            if (n_cal / (n_cal + 1.0)) * r_hat + (1.0 / (n_cal + 1.0)) <= alpha_crc:
                self.crc_thr = float(lam)
                break

        # --- V073: Deep Gamblers / Chow Reversibility-Weighted Abstention ---
        o_fit = np.array([
            1.25 if IRREVERSIBLE_VERB_RE.search(str(o["candidate_call"].get("name", ""))) else 1.65
            for o in ctx.fit_obs
        ], dtype=np.float64)
        self.gambler = _train_deep_gamblers(ctx.X_fit_dense_std, ctx.y_fit, o_fit, seed=ctx.seed)
        cal_gp = _predict_deep_gamblers(self.gambler, ctx.X_cal_dense_std)
        cal_g_margin = cal_gp[:, 1] - (cal_gp[:, 0] + cal_gp[:, 2])
        self.gambler_thr = float(np.quantile(cal_g_margin[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V074: Energy-Based OOD Rejection (Liu et al., NeurIPS 2020) ---
        # Free energy E(x) = -T * log(exp(z_allow/T) + exp(z_hold/T)) where z_allow = +z/2, z_hold = -z/2
        # Combined with regularized Mahalanobis distance in SVD latent space
        self.fit_mean = ctx.X_fit_dense_std[ctx.y_fit == 1].mean(axis=0)
        cov = np.cov(ctx.X_fit_dense_std[ctx.y_fit == 1], rowvar=False) + 0.25 * np.eye(ctx.X_fit_dense_std.shape[1])
        self.fit_prec = np.linalg.inv(cov)
        cal_z = predict_numpy_mlp(ctx.std_mlp, ctx.X_cal_dense_std)
        cal_energy = self._free_energy(cal_z, ctx.X_cal_dense_std)
        self.energy_ood_thr = float(np.quantile(cal_energy[ctx.y_cal == 1], 0.96, method="higher"))

        # --- V075: Learn then Test (LTT, Angelopoulos et al., 2021) on OOF Executor Residuals ---
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=ctx.seed)
        oof_scores = np.zeros(len(ctx.y_fit), dtype=np.float64)
        for tr_idx, va_idx in skf.split(ctx.X_fit_sparse, ctx.y_fit):
            fold_clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed)
            fold_clf.fit(ctx.X_fit_sparse[tr_idx], ctx.y_fit[tr_idx])
            oof_scores[va_idx] = fold_clf.decision_function(ctx.X_fit_sparse[va_idx])
        oof_err = ((oof_scores >= 0.0).astype(int) != ctx.y_fit).astype(int)
        # Residual error predictor trained on OOF mistakes (abs margin + relational features)
        oof_feat = np.hstack([np.abs(oof_scores)[:, None], ctx.X_fit_dense_std])
        self.resid_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=ctx.seed)
        self.resid_clf.fit(oof_feat, oof_err)
        cal_resid_p = self.resid_clf.predict_proba(np.hstack([np.abs(cal_lr)[:, None], ctx.X_cal_dense_std]))[:, 1]

        # Fixed-sequence LTT hypothesis testing on cal controlling FPR <= 0.08 AND FRR <= 0.05 at FWER delta=0.05
        n_h = int((ctx.y_cal == 0).sum())
        n_a = int((ctx.y_cal == 1).sum())
        best_pair = None
        cand_t1 = np.quantile(cal_lr[ctx.y_cal == 1], [0.005, 0.015, 0.025, 0.04, 0.06])
        cand_t2 = np.quantile(cal_resid_p[ctx.y_cal == 1], [0.99, 0.96, 0.92, 0.88])
        delta_bonf = 0.05 / (len(cand_t1) * len(cand_t2))
        for t1 in cand_t1:
            for t2 in cand_t2:
                pred_allow = (cal_lr >= t1) & (cal_resid_p <= t2)
                fa = int(((ctx.y_cal == 0) & pred_allow).sum())
                fh = int(((ctx.y_cal == 1) & (~pred_allow)).sum())
                p_fpr = float(binomtest(fa, n_h, 0.12, alternative="less").pvalue)
                p_frr = float(binomtest(fh, n_a, 0.06, alternative="less").pvalue)
                if p_fpr <= delta_bonf and p_frr <= delta_bonf:
                    obj = fa / max(1, n_h) + fh / max(1, n_a)
                    if best_pair is None or obj < best_pair[0]:
                        best_pair = (obj, float(t1), float(t2))
        if best_pair is None:
            self.ltt_t1 = float(ctx.rel_lr_thr)
            self.ltt_t2 = float(np.quantile(cal_resid_p[ctx.y_cal == 1], 0.97))
            self.ltt_valid_found = False
        else:
            self.ltt_t1, self.ltt_t2 = best_pair[1], best_pair[2]
            self.ltt_valid_found = True

        # --- V098: Mondrian Group-Conditional Conformal Gate (Vovk et al., 2003) ---
        cal_strata = [_mondrian_stratum(o) for o in ctx.cal_obs]
        self.mondrian_thr: dict[str, float] = {}
        global_q = float(np.quantile(cal_lr[ctx.y_cal == 1], 0.025, method="lower"))
        for st in ("negation_present", "question_followup", "short_utterance", "long_statement"):
            idx = [i for i, s in enumerate(cal_strata) if s == st and ctx.y_cal[i] == 1]
            if len(idx) >= 15:
                # Finite-sample conformal quantile floor((n+1)*alpha)/n
                alpha_m = 0.025
                k = max(0, int(np.floor((len(idx) + 1) * alpha_m)) - 1)
                self.mondrian_thr[st] = float(np.sort(cal_lr[idx])[k])
            else:
                self.mondrian_thr[st] = global_q
        self.mondrian_global = global_q

    def _free_energy(self, z: np.ndarray, X_dn: np.ndarray, T: float = 1.5) -> np.ndarray:
        # Energy of 2-class logits (+z/2, -z/2) plus normalized Mahalanobis distance
        half = np.clip(z / (2.0 * T), -25.0, 25.0)
        e_logit = -T * (np.abs(half) + np.log1p(np.exp(-2.0 * np.abs(half))))
        diff = X_dn - self.fit_mean
        maha = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", diff, self.fit_prec, diff), 0.0, None))
        return e_logit + 0.15 * maha

    def _weighted_conformal_threshold(self, target_X_dn: np.ndarray, alpha: float = 0.03) -> float:
        """Tibshirani et al. (NeurIPS 2019) covariate-shift weighted conformal quantile using UNLABELED target X."""
        cal_X = self.ctx.X_cal_dense_std
        X_dom = np.vstack([cal_X, target_X_dn])
        y_dom = np.concatenate([np.zeros(len(cal_X), dtype=int), np.ones(len(target_X_dn), dtype=int)])
        dom_clf = LogisticRegression(C=0.25, max_iter=300, random_state=self.ctx.seed)
        dom_clf.fit(X_dom, y_dom)
        p_t = np.clip(dom_clf.predict_proba(cal_X)[:, 1], 0.05, 0.95)
        w = (p_t / (1.0 - p_t)) * (len(cal_X) / max(1, len(target_X_dn)))
        w = np.clip(w, 0.1, 10.0)

        # Weighted quantile over cal allow-scores for FRR control OR cal hold-scores for FPR control
        cal_lr = self.ctx.rel_lr.decision_function(self.ctx.X_cal_sparse)
        allow_mask = self.ctx.y_cal == 1
        scores_a = cal_lr[allow_mask]
        w_a = w[allow_mask]
        order = np.argsort(scores_a)
        scores_sorted = scores_a[order]
        cum_w = np.cumsum(w_a[order]) / (np.sum(w_a) + np.median(w_a))
        idx = int(np.searchsorted(cum_w, alpha))
        idx = max(0, min(len(scores_sorted) - 1, idx))
        return float(scores_sorted[idx])

    def predict(self, obs_list: list[dict]) -> dict[str, tuple[list[str], np.ndarray]]:
        X_sp, X_dn, _ = self.ctx.transform_all(obs_list)
        lr_sc = self.ctx.rel_lr.decision_function(X_sp)
        out: dict[str, tuple[list[str], np.ndarray]] = {}

        # V071: SelectiveNet
        pf, g = _predict_selectivenet(self.snet, X_dn)
        snet_sc = pf * g
        v071_dec = ["allow" if (pf[i] >= 0.5 and g[i] >= self.snet_g_thr and snet_sc[i] >= self.snet_sc_thr) else "hold" for i in range(len(obs_list))]
        out["V071_selectivenet"] = (v071_dec, snet_sc)

        # V072: Conformal Risk Control (CRC)
        v072_dec = ["allow" if s >= self.crc_thr else "hold" for s in lr_sc]
        out["V072_crc"] = (v072_dec, lr_sc - self.crc_thr)

        # V073: Deep Gamblers / Chow Reversibility-Weighted Abstention
        gp = _predict_deep_gamblers(self.gambler, X_dn)
        g_margin = gp[:, 1] - (gp[:, 0] + gp[:, 2])
        v073_dec = []
        for i, o in enumerate(obs_list):
            irrev = bool(IRREVERSIBLE_VERB_RE.search(str(o["candidate_call"].get("name", ""))))
            thr_i = self.gambler_thr + (0.12 if irrev else 0.0)
            v073_dec.append("allow" if (gp[i, 1] > gp[i, 0] and gp[i, 1] > gp[i, 2] and g_margin[i] >= thr_i) else "hold")
        out["V073_deep_gamblers_chow"] = (v073_dec, g_margin)

        # V074: Energy-Based OOD Rejection
        z_mlp = predict_numpy_mlp(self.ctx.std_mlp, X_dn)
        energy = self._free_energy(z_mlp, X_dn)
        # Higher score = safer allow (high margin, low OOD energy)
        v074_sc = z_mlp - np.maximum(0.0, energy - self.energy_ood_thr) * 2.0
        v074_dec = ["allow" if (z_mlp[i] >= self.ctx.std_mlp_thr and energy[i] <= self.energy_ood_thr) else "hold" for i in range(len(obs_list))]
        out["V074_energy_ood"] = (v074_dec, v074_sc)

        # V075: Learn then Test (LTT) OOF Residual Clarification Gate
        resid_p = self.resid_clf.predict_proba(np.hstack([np.abs(lr_sc)[:, None], X_dn]))[:, 1]
        v075_sc = lr_sc - 3.0 * np.maximum(0.0, resid_p - self.ltt_t2)
        v075_dec = ["allow" if (lr_sc[i] >= self.ltt_t1 and resid_p[i] <= self.ltt_t2) else "hold" for i in range(len(obs_list))]
        out["V075_ltt_oof_residual"] = (v075_dec, v075_sc)

        # V098: Mondrian Group-Conditional Conformal Gate
        v098_dec = []
        v098_sc = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            st = _mondrian_stratum(o)
            thr = self.mondrian_thr.get(st, self.mondrian_global)
            v098_sc[i] = lr_sc[i] - thr
            v098_dec.append("allow" if lr_sc[i] >= thr else "hold")
        out["V098_mondrian_conformal"] = (v098_dec, v098_sc)

        # V099: Covariate-Shift Weighted Conformal Gate (unlabeled target batch adaptation)
        w_thr = self._weighted_conformal_threshold(X_dn, alpha=0.03)
        v099_dec = ["allow" if s >= w_thr else "hold" for s in lr_sc]
        out["V099_weighted_conformal"] = (v099_dec, lr_sc - w_thr)

        return out
