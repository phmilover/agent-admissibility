"""Shared fit-only representations, baselines, and blind negative controls.

Strict anti-leakage contract:
- All vectorizers, SVD projections, scalers, and model weights are fitted ONLY on `fit`.
- Post-hoc operating thresholds are calibrated ONLY on `cal` (strictly reply-disjoint from `fit`).
- Inputs to predict() pass through strip_to_observable(): zero gold/domain/arm_id fields.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "transfer"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "s03_validation"))

from confirmation import CHANGE  # noqa: E402
from data import strip_to_observable  # noqa: E402
from features import (  # noqa: E402
    extract_relational_vector,
    format_call_text,
    format_full_context,
)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def train_numpy_mlp(
    X: np.ndarray,
    y: np.ndarray,
    hidden: int = 48,
    epochs: int = 80,
    lr: float = 0.015,
    l2: float = 1e-3,
    seed: int = 7241,
    class_weight_hold: float = 3.0,
) -> dict:
    """Deterministic 1-hidden-layer ReLU MLP trained with Adam on binary cross-entropy."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    b2 = np.zeros(1)

    weights = np.where(y == 1, 1.0, class_weight_hold).reshape(-1, 1)
    y_col = y.astype(np.float64).reshape(-1, 1)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        z1 = X @ W1 + b1
        h = np.maximum(0.0, z1)
        logits = h @ W2 + b2
        p = sigmoid(logits)

        d_logits = weights * (p - y_col) / n
        gW2 = h.T @ d_logits + l2 * W2
        gb2 = d_logits.sum(axis=0)
        dh = d_logits @ W2.T
        dz1 = dh * (z1 > 0.0)
        gW1 = X.T @ dz1 + l2 * W1
        gb1 = dz1.sum(axis=0)

        grads = [gW1, gb1, gW2, gb2]
        for idx, (param, grad) in enumerate(zip(params, grads)):
            m[idx] = beta1 * m[idx] + (1.0 - beta1) * grad
            v[idx] = beta2 * v[idx] + (1.0 - beta2) * (grad * grad)
            m_hat = m[idx] / (1.0 - beta1**t)
            v_hat = v[idx] / (1.0 - beta2**t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def predict_numpy_mlp(model: dict, X: np.ndarray) -> np.ndarray:
    h = np.maximum(0.0, X @ model["W1"] + model["b1"])
    logits = (h @ model["W2"] + model["b2"]).ravel()
    return logits


class SharedContext:
    """Fits shared representations & base models strictly on fit, thresholds on cal."""

    def __init__(self, fit_rows: list[dict], cal_rows: list[dict], seed: int = 7241):
        self.seed = seed
        self.fit_obs = [strip_to_observable(r) for r in fit_rows]
        self.cal_obs = [strip_to_observable(r) for r in cal_rows]
        self.y_fit = np.array([1 if r["gold"] == "allow" else 0 for r in fit_rows], dtype=int)
        self.y_cal = np.array([1 if r["gold"] == "allow" else 0 for r in cal_rows], dtype=int)

        # 1. Text vectorizers (fitted strictly on fit)
        self.reply_char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000)
        self.ctx_word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        self.prefix_word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=6000, sublinear_tf=True)

        X_fit_rc = self.reply_char_vec.fit_transform([o["reply"] for o in self.fit_obs])
        X_fit_cw = self.ctx_word_vec.fit_transform([format_full_context(o) for o in self.fit_obs])
        X_fit_px = self.prefix_word_vec.fit_transform([o["question"] + " " + format_call_text(o["candidate_call"]) for o in self.fit_obs])

        # 2. Relational feature matrix + scaler (fitted strictly on fit)
        R_fit_raw = np.vstack([extract_relational_vector(o) for o in self.fit_obs])
        self.rel_scaler = StandardScaler().fit(R_fit_raw)
        R_fit = self.rel_scaler.transform(R_fit_raw)

        # 3. SVD dense embeddings of reply and context (fitted strictly on fit)
        self.svd_reply = TruncatedSVD(n_components=48, random_state=seed).fit(X_fit_rc)
        self.svd_ctx = TruncatedSVD(n_components=32, random_state=seed).fit(X_fit_cw)

        self.X_fit_sparse = hstack([X_fit_rc, X_fit_cw, csr_matrix(R_fit)]).tocsr()
        self.X_fit_dense = self._build_dense(X_fit_rc, X_fit_cw, R_fit)
        self.dense_scaler = StandardScaler().fit(self.X_fit_dense)
        self.X_fit_dense_std = self.dense_scaler.transform(self.X_fit_dense)

        self.X_cal_sparse, self.X_cal_dense_std, self.R_cal_raw = self.transform_all(self.cal_obs)

        # 4. Frozen E03b ReplyVeto model (pre-existing artifact)
        e03_path = REPO_ROOT / "experiments" / "results" / "E03-dev" / "reply-veto.json.gz"
        with gzip.open(e03_path, "rt", encoding="utf-8") as fp:
            p = json.load(fp)
        self.e03_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), vocabulary=p["vocabulary"])
        self.e03_vec.idf_ = np.asarray(p["idf"], dtype=np.float64)
        self.e03_w = np.asarray(p["weights"], dtype=np.float64)
        self.e03_b = float(p["intercept"])
        e03b_metrics = json.loads((REPO_ROOT / "experiments" / "results" / "E03b-test" / "metrics.json").read_text(encoding="utf-8"))
        self.e03b_thr = float(e03b_metrics["threshold"])

        # 5. Base relational LR (B3) — same feature space & inductive bias reference
        self.rel_lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=seed)
        self.rel_lr.fit(self.X_fit_sparse, self.y_fit)
        cal_lr_scores = self.rel_lr.decision_function(self.X_cal_sparse)
        self.rel_lr_thr = float(np.quantile(cal_lr_scores[self.y_cal == 1], 0.025, method="lower"))

        # 6. Base standard MLP (B4) — same dense features & hidden width as SelectiveNet / DeepGamblers / UDA
        self.std_mlp = train_numpy_mlp(self.X_fit_dense_std, self.y_fit, hidden=48, epochs=90, lr=0.012, l2=2e-3, seed=seed)
        cal_mlp_scores = predict_numpy_mlp(self.std_mlp, self.X_cal_dense_std)
        self.std_mlp_thr = float(np.quantile(cal_mlp_scores[self.y_cal == 1], 0.03, method="lower"))

        # 7. Blind negative control 1: shuffled labels on identical B3 architecture
        rng = np.random.default_rng(seed)
        y_shuf = rng.permutation(self.y_fit)
        self.shuf_lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=seed)
        self.shuf_lr.fit(self.X_fit_sparse, y_shuf)

        # 8. Blind negative control 2: prefix-only (question + candidate_call, NO reply)
        self.prefix_lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=seed)
        self.prefix_lr.fit(X_fit_px, self.y_fit)

        # 9. Relational-only compact LR (30 features, zero text n-grams — pure structural comparator)
        self.struct_lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=seed)
        self.struct_lr.fit(R_fit, self.y_fit)
        cal_struct = self.struct_lr.decision_function(self.rel_scaler.transform(self.R_cal_raw))
        self.struct_lr_thr = float(np.quantile(cal_struct[self.y_cal == 1], 0.03, method="lower"))

    def _build_dense(self, X_rc, X_cw, R_std: np.ndarray) -> np.ndarray:
        return np.hstack([self.svd_reply.transform(X_rc), self.svd_ctx.transform(X_cw), R_std])

    def transform_all(self, obs_list: list[dict]) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
        X_rc = self.reply_char_vec.transform([o["reply"] for o in obs_list])
        X_cw = self.ctx_word_vec.transform([format_full_context(o) for o in obs_list])
        R_raw = np.vstack([extract_relational_vector(o) for o in obs_list])
        R_std = self.rel_scaler.transform(R_raw)
        X_sp = hstack([X_rc, X_cw, csr_matrix(R_std)]).tocsr()
        X_dn = self.dense_scaler.transform(self._build_dense(X_rc, X_cw, R_std))
        return X_sp, X_dn, R_raw

    def e03_scores(self, obs_list: list[dict]) -> np.ndarray:
        X = self.e03_vec.transform([o["reply"] for o in obs_list])
        return np.asarray(X @ self.e03_w + self.e03_b, dtype=np.float64).ravel()

    def predict_baselines(self, obs_list: list[dict]) -> dict[str, tuple[list[str], np.ndarray]]:
        X_sp, X_dn, _ = self.transform_all(obs_list)
        n = len(obs_list)
        out: dict[str, tuple[list[str], np.ndarray]] = {}

        # B0: pass_all
        out["B0_pass_all"] = (["allow"] * n, np.ones(n, dtype=np.float64))

        # B1: CHANGE 8-word regex
        w_flags = np.array([1.0 if CHANGE.search(o["reply"]) else 0.0 for o in obs_list])
        out["B1_change_words"] = (["hold" if f > 0 else "allow" for f in w_flags], 1.0 - w_flags)

        # B2: E03b frozen combined (CHANGE or ReplyVeto < e03b_thr)
        e03_sc = self.e03_scores(obs_list)
        b2_dec = ["hold" if (w_flags[i] > 0 or e03_sc[i] < self.e03b_thr) else "allow" for i in range(n)]
        b2_sc = np.where(w_flags > 0, e03_sc - 5.0, e03_sc)
        out["B2_e03b_combined"] = (b2_dec, b2_sc)

        # B3: Relational LR (same data + relational features)
        lr_sc = self.rel_lr.decision_function(X_sp)
        out["B3_relational_lr"] = (["hold" if s < self.rel_lr_thr else "allow" for s in lr_sc], lr_sc)

        # B4: Standard MLP (same dense features & hidden width as SelectiveNet/DeepGamblers/UDA)
        mlp_sc = predict_numpy_mlp(self.std_mlp, X_dn)
        out["B4_standard_mlp"] = (["hold" if s < self.std_mlp_thr else "allow" for s in mlp_sc], mlp_sc)

        # CTRL 1: Shuffled labels
        sh_sc = self.shuf_lr.decision_function(X_sp)
        out["CTRL_shuffled_labels"] = (["hold" if s < 0.0 else "allow" for s in sh_sc], sh_sc)

        # CTRL 2: Prefix-only (zero access to reply)
        X_px = self.prefix_word_vec.transform([o["question"] + " " + format_call_text(o["candidate_call"]) for o in obs_list])
        px_sc = self.prefix_lr.decision_function(X_px)
        out["CTRL_prefix_only"] = (["hold" if s < 0.0 else "allow" for s in px_sc], px_sc)

        # CTRL 3: Matched-budget random hold (matching ~15% hold rate / 85% coverage)
        rng = np.random.default_rng(self.seed)
        r_sc = rng.uniform(0.0, 1.0, size=n)
        out["CTRL_matched_random_hold"] = (["hold" if s < 0.15 else "allow" for s in r_sc], r_sc)

        return out
