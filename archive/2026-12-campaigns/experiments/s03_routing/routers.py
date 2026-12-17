"""Ten distinct, literature-grounded routing & combination mechanisms (M01-M10) plus baselines.

Every method consumes ONLY frozen Level-0 component outputs (C1..C6) and observable
domain-agnostic state/context features S. All fitting occurs strictly on train/fit OOF
and calibration strictly on train/cal. Zero peeking at dev, test, Taskmaster-3,
mixture-control, or blinded replica sets.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from components import COMPONENT_NAMES, SEED

EPS = 1e-4
CAL_ALLOW_QUANTILE = 0.015  # Uniform preregistered operating point: 1.5% cal FRR (98.5% allow recall)


def safe_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, EPS, 1.0 - EPS)
    return logit(p_c)


def calibrate_allow_threshold(scores_cal: np.ndarray, y_cal: np.ndarray, q: float = CAL_ALLOW_QUANTILE) -> float:
    allow_scores = scores_cal[y_cal == 1]
    return float(np.quantile(allow_scores, q, method="lower"))


def asymmetric_log_loss(y: np.ndarray, p: np.ndarray, w_hold: float = 5.0, w_allow: float = 1.0) -> float:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    w = np.where(y == 0, w_hold, w_allow)
    return float(np.mean(w * (-(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))))


@dataclass
class MethodOutput:
    name: str
    scores: np.ndarray        # higher = allow
    decisions: list[str]      # "allow" or "hold"
    latency_ms_per_turn: float
    active_components_mean: float
    diagnostics: dict[str, Any]


# ---------------- M01: Stacking (Wolpert 1992; Breiman 1996) ---------------- #

class M01Stacking:
    name = "M01_stacking_oof_meta"

    def _meta_X(self, P: np.ndarray) -> np.ndarray:
        L = safe_logit(P)
        # Pairwise disagreement features between modality groups: lexical(0), surface(1,2), state(3,4,5)
        lex_vs_state = np.abs(P[:, 0] - P[:, 3])
        e03_vs_state = np.abs(P[:, 1] - P[:, 3])
        std_all = np.std(P, axis=1)
        min_all = np.min(P, axis=1)
        return np.column_stack([L, lex_vs_state, e03_vs_state, std_all, min_all])

    def fit(self, P_oof: np.ndarray, y_fit: np.ndarray, P_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self.scaler = StandardScaler().fit(self._meta_X(P_oof))
        self.clf = LogisticRegression(C=0.5, class_weight="balanced", solver="lbfgs", random_state=SEED).fit(
            self.scaler.transform(self._meta_X(P_oof)), y_fit
        )
        cal_scores = self.clf.decision_function(self.scaler.transform(self._meta_X(P_cal)))
        self.threshold = calibrate_allow_threshold(cal_scores, y_cal)

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        s = self.clf.decision_function(self.scaler.transform(self._meta_X(P)))
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        return MethodOutput(
            self.name, s, dec, ms, 6.0,
            {"meta_coefs": [round(float(c), 4) for c in self.clf.coef_[0]], "threshold": round(self.threshold, 4)},
        )


# ---------------- M02: Caruana Forward Ensemble Selection (ICML 2004) ---------------- #

class M02CaruanaForwardSelection:
    name = "M02_caruana_forward_selection"

    def _expand_library(self, P: np.ndarray) -> np.ndarray:
        # 12-model library: 6 calibrated components at temperature 1.0 + 6 sharpened views (T=0.65)
        L = safe_logit(P)
        P_sharp = expit(L / 0.65)
        return np.hstack([P, P_sharp])

    def fit(self, P_cal: np.ndarray, y_cal: np.ndarray, n_steps: int = 25, n_bags: int = 10) -> None:
        lib = self._expand_library(P_cal)
        n, m = lib.shape
        rng = np.random.default_rng(SEED)
        bag_weights = np.zeros(m, dtype=np.float64)

        for _ in range(n_bags):
            idx = rng.choice(n, size=n, replace=True)
            L_b = lib[idx]
            y_b = y_cal[idx]
            # Init with top-2 models minimizing asymmetric log-loss
            indiv = [asymmetric_log_loss(y_b, L_b[:, j]) for j in range(m)]
            top2 = list(np.argsort(indiv)[:2])
            counts = np.zeros(m, dtype=np.float64)
            for j in top2:
                counts[j] += 1.0
            cur_sum = L_b[:, top2].sum(axis=1)
            k = len(top2)
            for _step in range(n_steps - k):
                best_j = 0
                best_loss = float("inf")
                for j in range(m):
                    cand_p = (cur_sum + L_b[:, j]) / (k + 1)
                    loss = asymmetric_log_loss(y_b, cand_p)
                    if loss < best_loss:
                        best_loss = loss
                        best_j = j
                counts[best_j] += 1.0
                cur_sum = cur_sum + L_b[:, best_j]
                k += 1
            bag_weights += counts / counts.sum()

        self.weights = bag_weights / bag_weights.sum()
        # Collapse weight onto base 6 components for accounting
        self.base_weights = self.weights[:6] + self.weights[6:]
        self.active_count = float(np.sum(self.base_weights > 1e-6))
        cal_p = lib @ self.weights
        cal_scores = safe_logit(cal_p)
        self.threshold = calibrate_allow_threshold(cal_scores, y_cal)

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        lib = self._expand_library(P)
        s = safe_logit(lib @ self.weights)
        ms = base_ms * (self.active_count / 6.0) + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        return MethodOutput(
            self.name, s, dec, ms, self.active_count,
            {
                "base_component_weights": {k: round(float(w), 4) for k, w in zip(COMPONENT_NAMES, self.base_weights)},
                "threshold": round(self.threshold, 4),
            },
        )


# ---------------- M03: Learned Mixture of Experts Gate (Jacobs et al. 1991) ---------------- #

class M03MixtureOfExpertsGate:
    name = "M03_moe_context_gate"

    def _gate_Z(self, S: np.ndarray) -> np.ndarray:
        # Strictly observable regime features: change, assent, neg, benign_neg, novel_num_cnt,
        # novel_num_ratio, modality_conflict, deferral, side_q, reply_len_log, polite_conflict
        cols = [0, 1, 2, 3, 4, 6, 9, 11, 12, 13, 15]
        return S[:, cols]

    def fit(self, P_oof: np.ndarray, S_fit: np.ndarray, y_fit: np.ndarray, P_cal: np.ndarray, S_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self.scaler = StandardScaler().fit(self._gate_Z(S_fit))
        Z = self.scaler.transform(self._gate_Z(S_fit))
        n, d = Z.shape
        K = P_oof.shape[1]
        P_c = np.clip(P_oof, EPS, 1.0 - EPS)
        w_sample = np.where(y_fit == 0, 5.0, 1.0)
        reg = 1.0

        def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[: K * d].reshape(K, d)
            b = theta[K * d :]
            logits = Z @ W.T + b[None, :]  # (n, K)
            G = softmax(logits, axis=1)
            p_mix = np.clip(np.sum(G * P_c, axis=1), 1e-6, 1.0 - 1e-6)
            nll = -np.mean(w_sample * (y_fit * np.log(p_mix) + (1.0 - y_fit) * np.log(1.0 - p_mix)))
            loss = nll + 0.5 * reg * float(np.sum(W * W)) / n

            # Exact gradient dLoss/d(logits)
            # d(-w*(y log p + (1-y) log(1-p))) / dp = -w * (y/p - (1-y)/(1-p))
            d_pmix = -(w_sample / n) * (y_fit / p_mix - (1.0 - y_fit) / (1.0 - p_mix))
            dG = d_pmix[:, None] * P_c
            # Softmax Jacobian-vector product: G * (dG - sum(G*dG))
            dot = np.sum(G * dG, axis=1, keepdims=True)
            d_logits = G * (dG - dot)
            dW = d_logits.T @ Z + (reg / n) * W
            db = np.sum(d_logits, axis=0)
            return float(loss), np.concatenate([dW.ravel(), db])

        init = np.zeros(K * d + K, dtype=np.float64)
        res = minimize(obj_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.W = res.x[: K * d].reshape(K, d)
        self.b = res.x[K * d :]

        cal_p, _ = self._score_and_gates(P_cal, S_cal)
        self.threshold = calibrate_allow_threshold(safe_logit(cal_p), y_cal)

    def _score_and_gates(self, P: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = self.scaler.transform(self._gate_Z(S))
        G = softmax(Z @ self.W.T + self.b[None, :], axis=1)
        p_mix = np.sum(G * np.clip(P, EPS, 1.0 - EPS), axis=1)
        return p_mix, G

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        p_mix, G = self._score_and_gates(P, S)
        s = safe_logit(p_mix)
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        ent = float(np.mean(-np.sum(G * np.log(np.clip(G, 1e-9, 1.0)), axis=1)))
        return MethodOutput(
            self.name, s, dec, ms, 6.0,
            {
                "mean_gate_weights": {k: round(float(w), 4) for k, w in zip(COMPONENT_NAMES, G.mean(axis=0))},
                "mean_gate_entropy": round(ent, 4),
                "max_entropy": round(math.log(6.0), 4),
                "threshold": round(self.threshold, 4),
            },
        )


# ---------------- M04: Cost-Sensitive Sequential Cascade (Trapeznikov & Saligrama 2013) ---------------- #

class M04CostSensitiveCascade:
    name = "M04_cost_sensitive_cascade"

    def fit(self, P_cal: np.ndarray, S_cal: np.ndarray, y_cal: np.ndarray) -> None:
        # Stage 1: cheap lexical C1 + observable clean-assent gate (cost=0.05)
        # Stage 2: state evidence C4 + word linear C3 (cost=0.30)
        # Stage 3: full ensemble C1..C6 (cost=1.00)
        s1 = safe_logit(P_cal[:, 0])
        s2 = safe_logit(0.5 * P_cal[:, 2] + 0.5 * P_cal[:, 3])
        s3 = safe_logit(np.mean(P_cal, axis=1))
        self.t3 = calibrate_allow_threshold(s3, y_cal)

        # Optimize sequential exit bands on train/cal minimizing E[5*FA + 1*FH + 0.15*compute_cost]
        best_risk = float("inf")
        best_params = (10.0, -10.0, 10.0, -10.0)
        # Stage-1 early allow only if zero novel numbers/modality/deferral/policy flags
        s1_clean = (S_cal[:, 0] == 0) & (S_cal[:, 4] == 0) & (S_cal[:, 9] == 0) & (S_cal[:, 10] == 0) & (S_cal[:, 11] == 0)
        q1_hi_grid = np.quantile(s1[y_cal == 1], [0.20, 0.35, 0.50, 0.70, 0.90])
        q1_lo_grid = np.quantile(s1[y_cal == 0], [0.20, 0.40, 0.60])
        q2_hi_grid = np.quantile(s2[y_cal == 1], [0.10, 0.25, 0.45, 0.70])
        q2_lo_grid = np.quantile(s2[y_cal == 0], [0.30, 0.50, 0.70])

        for t1_hi in q1_hi_grid:
            for t1_lo in q1_lo_grid:
                if t1_lo >= t1_hi:
                    continue
                e1_allow = s1_clean & (s1 >= t1_hi)
                e1_hold = (s1 <= t1_lo) & (S_cal[:, 3] == 0)  # never early-hold benign negation
                rem1 = ~(e1_allow | e1_hold)
                for t2_hi in q2_hi_grid:
                    for t2_lo in q2_lo_grid:
                        if t2_lo >= t2_hi:
                            continue
                        e2_allow = rem1 & (s2 >= t2_hi)
                        e2_hold = rem1 & (s2 <= t2_lo)
                        rem2 = rem1 & ~(e2_allow | e2_hold)
                        pred_allow = e1_allow | e2_allow | (rem2 & (s3 >= self.t3))
                        fa = np.mean((y_cal == 0) & pred_allow)
                        fh = np.mean((y_cal == 1) & (~pred_allow))
                        comp = np.mean(
                            np.where(e1_allow | e1_hold, 0.05, np.where(e2_allow | e2_hold, 0.30, 1.00))
                        )
                        risk = 5.0 * fa + 1.0 * fh + 0.08 * comp
                        if risk < best_risk:
                            best_risk = float(risk)
                            best_params = (float(t1_hi), float(t1_lo), float(t2_hi), float(t2_lo))

        self.t1_hi, self.t1_lo, self.t2_hi, self.t2_lo = best_params

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float, comp_ms: dict[str, float]) -> MethodOutput:
        t0 = time.perf_counter()
        s1 = safe_logit(P[:, 0])
        s2 = safe_logit(0.5 * P[:, 2] + 0.5 * P[:, 3])
        s3 = safe_logit(np.mean(P, axis=1))
        s1_clean = (S[:, 0] == 0) & (S[:, 4] == 0) & (S[:, 9] == 0) & (S[:, 10] == 0) & (S[:, 11] == 0)

        e1_allow = s1_clean & (s1 >= self.t1_hi)
        e1_hold = (s1 <= self.t1_lo) & (S[:, 3] == 0)
        rem1 = ~(e1_allow | e1_hold)
        e2_allow = rem1 & (s2 >= self.t2_hi)
        e2_hold = rem1 & (s2 <= self.t2_lo)
        rem2 = rem1 & ~(e2_allow | e2_hold)

        final_scores = np.where(e1_allow | e1_hold, s1, np.where(e2_allow | e2_hold, s2, s3))
        pred_allow = e1_allow | e2_allow | (rem2 & (s3 >= self.t3))
        dec = ["allow" if a else "hold" for a in pred_allow]

        f1 = float(np.mean(e1_allow | e1_hold))
        f2 = float(np.mean(e2_allow | e2_hold))
        f3 = float(np.mean(rem2))
        c1_ms = comp_ms["C1_lexical_incumbent"]
        c2_ms = c1_ms + comp_ms["C3_word_ngram_linear"] + comp_ms["C4_state_evidence_tracker"]
        eff_ms = f1 * c1_ms + f2 * c2_ms + f3 * base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        active = f1 * 1.0 + f2 * 3.0 + f3 * 6.0
        return MethodOutput(
            self.name, final_scores, dec, eff_ms, active,
            {
                "stage1_exit_frac": round(f1, 4),
                "stage2_exit_frac": round(f2, 4),
                "stage3_full_frac": round(f3, 4),
                "compute_savings_vs_full": round(1.0 - active / 6.0, 4),
            },
        )


# ---------------- M05: Product of Experts (Hinton 2002) ---------------- #

class M05ProductOfExperts:
    name = "M05_product_of_experts"

    def fit(self, P_oof: np.ndarray, y_fit: np.ndarray, P_cal: np.ndarray, y_cal: np.ndarray) -> None:
        L_oof = safe_logit(P_oof)
        K = L_oof.shape[1]
        w_s = np.where(y_fit == 0, 5.0, 1.0)

        def loss_fn(beta: np.ndarray) -> float:
            b = np.maximum(beta, 0.0)
            p = expit(L_oof @ b)
            p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
            nll = -np.mean(w_s * (y_fit * np.log(p_c) + (1.0 - y_fit) * np.log(1.0 - p_c)))
            return float(nll + 0.05 * np.sum((b - 1.0 / K) ** 2))

        res = minimize(loss_fn, np.full(K, 1.0 / K), bounds=[(0.0, 3.0)] * K, method="L-BFGS-B")
        self.beta = res.x
        cal_scores = safe_logit(P_cal) @ self.beta
        self.threshold = calibrate_allow_threshold(cal_scores, y_cal)

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        s = safe_logit(P) @ self.beta
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        return MethodOutput(
            self.name, s, dec, ms, float(np.sum(self.beta > 1e-4)),
            {"exponents_beta": {k: round(float(b), 4) for k, b in zip(COMPONENT_NAMES, self.beta)}, "threshold": round(self.threshold, 4)},
        )


# ---------------- M06: Dempster-Shafer Evidence Fusion with Conflict Abstention (Shafer 1976) ---------------- #

class M06DempsterShaferConflict:
    name = "M06_dempster_shafer_conflict"

    @staticmethod
    def _to_bpa(p: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mA = alpha * np.maximum(0.0, 2.0 * p - 1.0)
        mH = alpha * np.maximum(0.0, 1.0 - 2.0 * p)
        mU = 1.0 - mA - mH
        return mA, mH, mU

    @staticmethod
    def _combine(bpa1: tuple[np.ndarray, np.ndarray, np.ndarray], bpa2: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a1, h1, u1 = bpa1
        a2, h2, u2 = bpa2
        K = a1 * h2 + h1 * a2
        denom = np.maximum(1.0 - K, 1e-6)
        mA = (a1 * a2 + a1 * u2 + u1 * a2) / denom
        mH = (h1 * h2 + h1 * u2 + u1 * h2) / denom
        mU = (u1 * u2) / denom
        return mA, mH, mU, K

    def _fuse(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # 3 distinct evidence modalities:
        # Modality 1: Lexical (C1)
        # Modality 2: Surface text models (mean of C2, C3)
        # Modality 3: Relational state & group-balanced models (mean of C4, C5, C6)
        p_lex = P[:, 0]
        p_txt = 0.5 * (P[:, 1] + P[:, 2])
        p_st = (P[:, 3] + P[:, 4] + P[:, 5]) / 3.0

        b1 = self._to_bpa(p_lex, self.alphas[0])
        b2 = self._to_bpa(p_txt, self.alphas[1])
        b3 = self._to_bpa(p_st, self.alphas[2])

        mA12, mH12, mU12, K12 = self._combine(b1, b2)
        mA, mH, mU, K123 = self._combine((mA12, mH12, mU12), b3)
        total_K = 1.0 - (1.0 - K12) * (1.0 - K123)
        betP_allow = mA + 0.5 * mU
        return betP_allow, total_K

    def fit(self, P_cal: np.ndarray, y_cal: np.ndarray) -> None:
        # Reliability discount alpha_m from cal Brier skill of each modality group (bounded in [0.45, 0.90])
        groups = [P_cal[:, 0], 0.5 * (P_cal[:, 1] + P_cal[:, 2]), (P_cal[:, 3] + P_cal[:, 4] + P_cal[:, 5]) / 3.0]
        self.alphas = []
        for g in groups:
            brier = float(np.mean((g - y_cal) ** 2))
            self.alphas.append(float(np.clip(0.92 - 1.5 * brier, 0.45, 0.90)))

        betP, K = self._fuse(P_cal)
        # Conflict abstention threshold: 99th percentile of conflict among true allows on cal
        self.tau_K = float(np.quantile(K[y_cal == 1], 0.99, method="higher"))
        # Combined continuous score penalizing conflict mass K
        cal_scores = safe_logit(betP) - 2.0 * K
        self.tau_B = calibrate_allow_threshold(cal_scores, y_cal)

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        betP, K = self._fuse(P)
        s = safe_logit(betP) - 2.0 * K
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        abstain = K > self.tau_K
        dec = ["hold" if (ab or v < self.tau_B) else "allow" for ab, v in zip(abstain, s)]
        return MethodOutput(
            self.name, s, dec, ms, 6.0,
            {
                "modality_alphas": [round(a, 4) for a in self.alphas],
                "tau_K": round(self.tau_K, 4),
                "conflict_abstain_frac": round(float(np.mean(abstain)), 4),
                "mean_conflict_K": round(float(np.mean(K)), 4),
            },
        )


# ---------------- M07: Error-Correcting Output Codes (Dietterich & Bakiri 1995) ---------------- #

class M07ECOCMultiTarget:
    name = "M07_ecoc_multi_target"
    # 4 observable behavioral classes x 7 dichotomizers (exhaustive 4-class ECOC, min Hamming dist = 4)
    # Classes:
    #   c0 = allow_clean (allow, no neg/change, short/no question)
    #   c1 = allow_complex_or_neg (allow with neg/change/question/long reply)
    #   c2 = hold_explicit (hold with CHANGE regex)
    #   c3 = hold_implicit_or_state (hold without CHANGE regex)
    CODE_MATRIX = np.array(
        [
            [+1, +1, +1, +1, +1, +1, +1],  # c0: allow_clean
            [+1, +1, +1, -1, -1, -1, -1],  # c1: allow_complex_or_neg
            [-1, +1, -1, +1, -1, +1, -1],  # c2: hold_explicit
            [-1, -1, +1, -1, +1, +1, -1],  # c3: hold_implicit_or_state
        ],
        dtype=np.float64,
    )

    @staticmethod
    def _assign_4class(y: np.ndarray, S: np.ndarray) -> np.ndarray:
        has_change = S[:, 0] > 0.5
        has_neg = S[:, 2] > 0.5
        side_q = S[:, 12] > 0.5
        long_rep = S[:, 13] > math.log1p(8)
        cls = np.zeros(len(y), dtype=int)
        for i in range(len(y)):
            if y[i] == 1:
                cls[i] = 1 if (has_change[i] or has_neg[i] or side_q[i] or long_rep[i]) else 0
            else:
                cls[i] = 2 if has_change[i] else 3
        return cls

    def _feat(self, P: np.ndarray, S: np.ndarray) -> np.ndarray:
        return np.hstack([safe_logit(P), S])

    def fit(self, P_oof: np.ndarray, S_fit: np.ndarray, y_fit: np.ndarray, P_cal: np.ndarray, S_cal: np.ndarray, y_cal: np.ndarray) -> None:
        c_fit = self._assign_4class(y_fit, S_fit)
        self.scaler = StandardScaler().fit(self._feat(P_oof, S_fit))
        X_fit = self.scaler.transform(self._feat(P_oof, S_fit))
        self.dichotomizers: list[LogisticRegression] = []
        for col in range(self.CODE_MATRIX.shape[1]):
            y_bin = (self.CODE_MATRIX[c_fit, col] > 0).astype(int)
            clf = LogisticRegression(C=0.5, class_weight="balanced", solver="lbfgs", random_state=SEED + col).fit(X_fit, y_bin)
            self.dichotomizers.append(clf)

        cal_scores = self._decode_margin(P_cal, S_cal)
        self.threshold = calibrate_allow_threshold(cal_scores, y_cal)

    def _decode_margin(self, P: np.ndarray, S: np.ndarray) -> np.ndarray:
        X = self.scaler.transform(self._feat(P, S))
        # Raw margins f_l(x) clipped for stable exponential loss-based decoding (Allwein et al. 2000)
        F = np.column_stack([np.clip(clf.decision_function(X), -5.0, 5.0) for clf in self.dichotomizers])  # (n, 7)
        # Distance to each of 4 codewords: sum_l log(1 + exp(-m_{c,l} * f_l(x)))
        dists = np.zeros((len(P), 4), dtype=np.float64)
        for c in range(4):
            dists[:, c] = np.sum(np.log1p(np.exp(-self.CODE_MATRIX[c][None, :] * F)), axis=1)
        # Allow margin: min distance to hold classes {2,3} minus min distance to allow classes {0,1}
        d_allow = np.minimum(dists[:, 0], dists[:, 1])
        d_hold = np.minimum(dists[:, 2], dists[:, 3])
        return d_hold - d_allow

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        s = self._decode_margin(P, S)
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        return MethodOutput(self.name, s, dec, ms, 6.0, {"n_dichotomizers": 7, "threshold": round(self.threshold, 4)})


# ---------------- M08: Nearest-Neighbor Local Expert Selection (Woods et al. 1997, DCS-LA) ---------------- #

class M08KNNLocalExpertSelection:
    name = "M08_knn_local_expert_dcs"

    def _context_X(self, P: np.ndarray, S: np.ndarray) -> np.ndarray:
        # Observable context + component agreement representation (16-dim)
        p_std = np.std(P, axis=1, keepdims=True)
        lex_state_gap = np.abs(P[:, [0]] - P[:, [3]])
        return np.hstack([S[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 15, 16]], p_std, lex_state_gap])

    def fit(self, P_cal: np.ndarray, S_cal: np.ndarray, y_cal: np.ndarray, k: int = 25) -> None:
        self.k = k
        self.scaler = StandardScaler().fit(self._context_X(P_cal, S_cal))
        self.bank_X = self.scaler.transform(self._context_X(P_cal, S_cal))
        # Asymmetric local competence loss per neighbor & expert on train/cal
        w = np.where(y_cal == 0, 5.0, 1.0)[:, None]
        self.bank_loss = w * ((P_cal - y_cal[:, None]) ** 2)  # (n_cal, 6)

        # Leave-one-out calibration scores on train/cal to set threshold honestly
        cal_scores, _ = self._route_scores(P_cal, S_cal, leave_one_out=True)
        self.threshold = calibrate_allow_threshold(cal_scores, y_cal)

    def _route_scores(self, P: np.ndarray, S: np.ndarray, leave_one_out: bool = False) -> tuple[np.ndarray, np.ndarray]:
        X = self.scaler.transform(self._context_X(P, S))
        # Pairwise squared Euclidean distances (n_query, n_bank)
        d2 = np.sum((X[:, None, :] - self.bank_X[None, :, :]) ** 2, axis=2)
        if leave_one_out:
            np.fill_diagonal(d2, np.inf)
        nn_idx = np.argpartition(d2, self.k, axis=1)[:, : self.k]
        nn_d = np.sqrt(np.take_along_axis(d2, nn_idx, axis=1))
        inv_w = 1.0 / (nn_d + 0.1)
        inv_w /= inv_w.sum(axis=1, keepdims=True)  # (n, k)

        # Weighted local risk per expert (n, 6)
        local_risk = np.einsum("nk,nkm->nm", inv_w, self.bank_loss[nn_idx])
        best_expert = np.argmin(local_risk, axis=1)
        # DCS-LA with tie-breaking among experts within 1% of minimum local risk
        min_risk = np.min(local_risk, axis=1, keepdims=True)
        eligible = local_risk <= (min_risk * 1.01 + 1e-6)
        weights = eligible.astype(np.float64)
        weights /= weights.sum(axis=1, keepdims=True)
        p_sel = np.sum(weights * P, axis=1)
        return safe_logit(p_sel), best_expert

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        s, chosen = self._route_scores(P, S, leave_one_out=False)
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        freq = {COMPONENT_NAMES[j]: round(float(np.mean(chosen == j)), 4) for j in range(len(COMPONENT_NAMES))}
        return MethodOutput(self.name, s, dec, ms, 6.0, {"selected_expert_freq": freq, "k": self.k, "threshold": round(self.threshold, 4)})


# ---------------- M09: Bayesian Model Averaging (Hoeting et al. 1999) ---------------- #

class M09BayesianModelAveraging:
    name = "M09_bayesian_model_averaging"

    def fit(self, P_cal: np.ndarray, y_cal: np.ndarray, eff_dof: dict[str, float]) -> None:
        n = len(y_cal)
        # Tempered BIC marginal log-likelihood approximation (preregistered T_BIC=25 to reflect finite-sample
        # epistemic uncertainty under domain shift without degenerate 100% single-model collapse)
        log_ev = np.zeros(P_cal.shape[1], dtype=np.float64)
        for j, cname in enumerate(COMPONENT_NAMES):
            p_c = np.clip(P_cal[:, j], 1e-6, 1.0 - 1e-6)
            ll = float(np.sum(y_cal * np.log(p_c) + (1.0 - y_cal) * np.log(1.0 - p_c)))
            d_eff = eff_dof[cname]
            log_ev[j] = (ll - 0.5 * d_eff * math.log(n)) / 25.0
        self.post_w = softmax(log_ev)
        self.epistemic_lambda = 1.5
        cal_s = self._score(P_cal)
        self.threshold = calibrate_allow_threshold(cal_s, y_cal)

    def _score(self, P: np.ndarray) -> np.ndarray:
        p_mean = P @ self.post_w
        # Epistemic variance across models under posterior P(M_k | D_cal)
        ep_var = ((P - p_mean[:, None]) ** 2) @ self.post_w
        p_adj = np.clip(p_mean - self.epistemic_lambda * np.sqrt(np.maximum(ep_var, 0.0)), EPS, 1.0 - EPS)
        return safe_logit(p_adj)

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        s = self._score(P)
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        return MethodOutput(
            self.name, s, dec, ms, 6.0,
            {"posterior_weights": {k: round(float(w), 4) for k, w in zip(COMPONENT_NAMES, self.post_w)}, "threshold": round(self.threshold, 4)},
        )


# ---------------- M10: Boosting Residual Errors over Frozen Incumbent (Friedman 2001) ---------------- #

class M10ResidualGradientBoosting:
    name = "M10_residual_gradient_boosting"

    def _incumbent_F0(self, P: np.ndarray) -> np.ndarray:
        # Frozen incumbent baseline margin: average log-odds of C1 (lexical) & C2 (E03 char-TFIDF)
        return 0.5 * safe_logit(P[:, 0]) + 0.5 * safe_logit(P[:, 1])

    def _res_X(self, P: np.ndarray, S: np.ndarray) -> np.ndarray:
        # Strictly state-evidence features + non-incumbent model scores (C3, C4, C5, C6)
        return np.hstack([S, safe_logit(P[:, 2:])])

    def fit(self, P_oof: np.ndarray, S_fit: np.ndarray, y_fit: np.ndarray, P_cal: np.ndarray, S_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self.nu = 0.08
        self.n_rounds = 40
        X = self._res_X(P_oof, S_fit)
        F = self._incumbent_F0(P_oof).copy()
        w_s = np.where(y_fit == 0, 3.0, 1.0)
        self.trees: list[DecisionTreeRegressor] = []

        for m in range(self.n_rounds):
            p = expit(F)
            # Negative gradient of weighted logistic loss w.r.t. F
            grad = w_s * (y_fit - p)
            tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20, random_state=SEED + m)
            tree.fit(X, grad)
            step = tree.predict(X)
            # Newton-style dampening for bounded additive step
            F += self.nu * np.clip(step, -2.0, 2.0)
            self.trees.append(tree)

        cal_s = self._score(P_cal, S_cal)
        self.threshold = calibrate_allow_threshold(cal_s, y_cal)

    def _score(self, P: np.ndarray, S: np.ndarray) -> np.ndarray:
        X = self._res_X(P, S)
        F = self._incumbent_F0(P).copy()
        for tree in self.trees:
            F += self.nu * np.clip(tree.predict(X), -2.0, 2.0)
        return F

    def predict(self, P: np.ndarray, S: np.ndarray, base_ms: float) -> MethodOutput:
        t0 = time.perf_counter()
        s = self._score(P, S)
        ms = base_ms + (time.perf_counter() - t0) * 1000.0 / max(1, len(P))
        dec = ["allow" if v >= self.threshold else "hold" for v in s]
        return MethodOutput(self.name, s, dec, ms, 6.0, {"n_rounds": self.n_rounds, "nu": self.nu, "threshold": round(self.threshold, 4)})
