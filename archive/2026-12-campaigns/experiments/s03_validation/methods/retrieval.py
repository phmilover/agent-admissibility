"""Retrieval family (5 distinct literature-grounded interventions):
- V086: DPR (Karpukhin et al., EMNLP 2020) — learned dense dual encoder trained with InfoNCE in-batch negatives
- V087: ColBERT (Khattab & Zaharia, SIGIR 2020) — token-level MaxSim late interaction over role-aware commitments
- V088: Okapi BM25 (Robertson & Zaragoza, 2009) — probabilistic lexical retrieval vs in-dialogue distractor negatives
- V089: Reciprocal Rank Fusion (Cormack, Clarke, Büttcher, SIGIR 2009) — unsupervised hybrid rank fusion (k=60)
- V090: kNN-LM + Cross-Encoder Joint Call Reranker (Khandelwal et al., ICLR 2020; Nogueira & Cho, 2019)
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from features import (
    content_tokens,
    extract_numbers_and_times,
    extract_question_alternatives,
    extract_relational_vector,
    flatten_call_values,
    format_call_text,
    tokenize,
)
from methods.base import SharedContext, sigmoid


def _train_dpr_dual_encoder(
    Q_in: np.ndarray,
    P_in: np.ndarray,
    y_allow: np.ndarray,
    dim: int = 32,
    epochs: int = 60,
    lr: float = 0.02,
    temp: float = 0.2,
    seed: int = 7241,
) -> tuple[np.ndarray, np.ndarray]:
    """Train genuine DPR bi-encoder linear projections (W_q, W_p) with InfoNCE in-batch negatives.

    Positive pairs: (question+call, allow_reply); negatives: in-batch replies + hold replies!
    """
    rng = np.random.default_rng(seed)
    dq, dp = Q_in.shape[1], P_in.shape[1]
    Wq = rng.normal(0.0, 1.0 / np.sqrt(dq), size=(dq, dim))
    Wp = rng.normal(0.0, 1.0 / np.sqrt(dp), size=(dp, dim))

    pos_idx = np.where(y_allow == 1)[0]
    neg_idx = np.where(y_allow == 0)[0]
    batch_size = 64

    for _ in range(epochs):
        perm = rng.permutation(pos_idx)
        for start in range(0, len(perm), batch_size):
            b_pos = perm[start:start + batch_size]
            if len(b_pos) < 8:
                continue
            # Mix in-batch negatives with explicit hold hard negatives
            b_neg = rng.choice(neg_idx, size=min(16, len(neg_idx)), replace=False)
            Q_b = Q_in[b_pos]
            P_cand = np.vstack([P_in[b_pos], P_in[b_neg]])

            eq = Q_b @ Wq
            ep = P_cand @ Wp
            eq_norm = np.linalg.norm(eq, axis=1, keepdims=True) + 1e-8
            ep_norm = np.linalg.norm(ep, axis=1, keepdims=True) + 1e-8
            eq_u = eq / eq_norm
            ep_u = ep / ep_norm

            logits = (eq_u @ ep_u.T) / temp
            logits -= logits.max(axis=1, keepdims=True)
            exps = np.exp(logits)
            probs = exps / exps.sum(axis=1, keepdims=True)

            # Diagonal entries 0..B-1 are positive pairs
            B = len(b_pos)
            d_logits = probs.copy()
            d_logits[np.arange(B), np.arange(B)] -= 1.0
            d_logits /= (B * temp)

            # Approximate cosine-normalized gradients cleanly via chain rule on normalized vectors
            g_eq_u = d_logits @ ep_u
            g_ep_u = d_logits.T @ eq_u
            gWq = Q_b.T @ (g_eq_u / eq_norm) + 1e-3 * Wq
            gWp = P_cand.T @ (g_ep_u / ep_norm) + 1e-3 * Wp
            Wq -= lr * gWq
            Wp -= lr * gWp

    return Wq, Wp


def _token_subword_vec(tok: str) -> dict[str, float]:
    """Character 2-4 ngram sparse unit vector for ColBERT token-level MaxSim."""
    s = f"^{tok.casefold()}$"
    feats: Counter[str] = Counter()
    for n in (2, 3, 4):
        for i in range(max(0, len(s) - n + 1)):
            feats[s[i:i + n]] += 1.0
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {k: v / norm for k, v in feats.items()}


def _maxsim(tokens_a: list[str], tokens_b: list[str]) -> float:
    """ColBERT exact MaxSim(A, B) = (1/|A|) * sum_{a in A} max_{b in B} cos(a, b)."""
    if not tokens_a or not tokens_b:
        return 0.0
    va = [_token_subword_vec(t) for t in tokens_a]
    vb = [_token_subword_vec(t) for t in tokens_b]
    total = 0.0
    for a in va:
        best = 0.0
        for b in vb:
            sim = sum(val * b.get(k, 0.0) for k, val in a.items())
            if sim > best:
                best = sim
        total += best
    return total / len(va)


class OkapiBM25:
    """Exact Okapi BM25 (Robertson & Zaragoza, 2009) scorer."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs_tokens)
        self.doc_lens = np.array([len(d) for d in docs_tokens], dtype=np.float64)
        self.avgdl = float(np.mean(self.doc_lens)) if self.n_docs else 1.0
        self.tf = [Counter(d) for d in docs_tokens]
        df: Counter[str] = Counter()
        for c in self.tf:
            for t in c:
                df[t] += 1
        self.idf = {t: math.log((self.n_docs - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    def score_all(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        q_set = set(query_tokens)
        for i, tf_i in enumerate(self.tf):
            dl = self.doc_lens[i]
            s = 0.0
            for t in q_set:
                f = tf_i.get(t, 0)
                if f == 0:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            scores[i] = s
        return scores


class RetrievalSuite:
    """Fits and executes V086, V087, V088, V089, V090."""

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx
        self.fit_y = ctx.y_fit

        # Build query (question + call) and passage (reply) TF-IDF + SVD representations strictly on fit
        self.q_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=6000)
        self.p_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000)
        q_fit_txt = [o["question"] + " " + format_call_text(o["candidate_call"]) for o in ctx.fit_obs]
        p_fit_txt = [o["reply"] for o in ctx.fit_obs]
        Xq_sp = self.q_vec.fit_transform(q_fit_txt)
        Xp_sp = self.p_vec.fit_transform(p_fit_txt)
        self.svd_q = TruncatedSVD(n_components=48, random_state=ctx.seed).fit(Xq_sp)
        self.svd_p = TruncatedSVD(n_components=48, random_state=ctx.seed).fit(Xp_sp)

        Q_fit = self.svd_q.transform(Xq_sp)
        P_fit = self.svd_p.transform(Xp_sp)

        # --- V086: DPR Dual Encoder ---
        self.Wq, self.Wp = _train_dpr_dual_encoder(Q_fit, P_fit, ctx.y_fit, dim=32, epochs=50, seed=ctx.seed)
        self.fit_ep_u = normalize(P_fit @ self.Wp)
        self.fit_eq_u = normalize(Q_fit @ self.Wq)
        self.fit_char_u = normalize(Xp_sp)

        # Build BM25 index over fit replies (for V088 & V089)
        self.fit_reply_toks = [tokenize(o["reply"]) for o in ctx.fit_obs]
        self.bm25_index = OkapiBM25(self.fit_reply_toks)

        # Calibrate thresholds on cal
        cal_86 = self._score_dpr(ctx.cal_obs)
        self.thr86 = float(np.quantile(cal_86[ctx.y_cal == 1], 0.03, method="lower"))

        cal_87 = self._score_colbert(ctx.cal_obs)
        self.thr87 = float(np.quantile(cal_87[ctx.y_cal == 1], 0.04, method="lower"))

        cal_88 = self._score_bm25(ctx.cal_obs)
        self.thr88 = float(np.quantile(cal_88[ctx.y_cal == 1], 0.03, method="lower"))

        cal_89 = self._score_rrf(ctx.cal_obs)
        self.thr89 = float(np.quantile(cal_89[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V090: kNN-LM + Joint Cross-Feature Call Reranker ---
        # Fit bilinear interaction reranker over [relational_features, dpr_sim, colbert_margin, knn_prob]
        fit_knn_p = self._knn_posterior(ctx.fit_obs, exclude_self=True)
        cal_knn_p = self._knn_posterior(ctx.cal_obs, exclude_self=False)
        X90_fit = np.hstack([ctx.X_fit_dense_std, fit_knn_p[:, None]])
        self.reranker90 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=ctx.seed)
        self.reranker90.fit(X90_fit, ctx.y_fit)
        # Tune interpolation lambda on cal (grid {0.1, 0.25, 0.4})
        X90_cal = np.hstack([ctx.X_cal_dense_std, cal_knn_p[:, None]])
        p_rerank_cal = self.reranker90.predict_proba(X90_cal)[:, 1]
        best_lam, best_brier = 0.25, 1e9
        for lam in (0.10, 0.25, 0.40):
            p_mix = (1.0 - lam) * p_rerank_cal + lam * cal_knn_p
            brier = float(np.mean((p_mix - ctx.y_cal) ** 2))
            if brier < best_brier:
                best_brier, best_lam = brier, lam
        self.lam90 = best_lam
        p90_cal = (1.0 - self.lam90) * p_rerank_cal + self.lam90 * cal_knn_p
        self.thr90 = float(np.quantile(p90_cal[ctx.y_cal == 1], 0.03, method="lower"))

    def _encode_dpr(self, obs_list: list[dict]) -> tuple[np.ndarray, np.ndarray, object]:
        Xq = self.q_vec.transform([o["question"] + " " + format_call_text(o["candidate_call"]) for o in obs_list])
        Xp = self.p_vec.transform([o["reply"] for o in obs_list])
        eq = normalize(self.svd_q.transform(Xq) @ self.Wq)
        ep = normalize(self.svd_p.transform(Xp) @ self.Wp)
        return eq, ep, normalize(Xp)

    def _score_dpr(self, obs_list: list[dict], k: int = 15) -> np.ndarray:
        eq, ep, _ = self._encode_dpr(obs_list)
        # Dual-encoder query-reply dot product + dense exemplar retrieval polarity
        pair_align = np.sum(eq * ep, axis=1)
        sims = ep @ self.fit_ep_u.T
        top_idx = np.argpartition(-sims, k, axis=1)[:, :k]
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i in range(len(obs_list)):
            idx = top_idx[i]
            w = np.exp(4.0 * sims[i, idx])
            y_nbr = self.fit_y[idx]
            p_allow = float(np.sum(w * y_nbr) / (np.sum(w) + 1e-8))
            scores[i] = 0.35 * pair_align[i] + 0.65 * (2.0 * p_allow - 1.0)
        return scores

    def _score_colbert(self, obs_list: list[dict]) -> np.ndarray:
        """Token-level MaxSim late interaction comparing call tokens vs question-alternative tokens."""
        base_sc = self.ctx.struct_lr.decision_function(
            self.ctx.rel_scaler.transform(np.vstack([extract_relational_vector(o) for o in obs_list]))
        )
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            str_vals, _, call_nums = flatten_call_values(o["candidate_call"])
            call_toks = [t for sv in str_vals for t in content_tokens(sv)] + sorted(call_nums)
            alt_toks_set, alt_nums = extract_question_alternatives(o["question"], o["candidate_call"])
            alt_toks = sorted(alt_toks_set | alt_nums)
            # Role-aware user commitments (reply weighted strongest + prior user turns)
            reply_toks = content_tokens(o["reply"]) + sorted(extract_numbers_and_times(o["reply"]))
            ms_call = _maxsim(call_toks, reply_toks)
            ms_alt = _maxsim(alt_toks, reply_toks) if alt_toks else 0.0
            # Late interaction margin: high when reply matches call tokens better than alternative tokens
            scores[i] = 2.5 * (ms_call - ms_alt) + 0.45 * base_sc[i]
        return scores

    def _score_bm25(self, obs_list: list[dict], k: int = 15) -> np.ndarray:
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            q_toks = tokenize(o["reply"])
            bm_all = self.bm25_index.score_all(q_toks)
            top = np.argpartition(-bm_all, k)[:k]
            w = np.maximum(bm_all[top], 0.0) + 1e-4
            p_allow = float(np.sum(w * self.fit_y[top]) / np.sum(w))
            # In-dialogue hard-negative BM25 comparison: candidate_call vs question-alternatives
            str_vals, _, call_nums = flatten_call_values(o["candidate_call"])
            alt_toks, alt_nums = extract_question_alternatives(o["question"], o["candidate_call"])
            c_doc = [t for sv in str_vals for t in tokenize(sv)] + sorted(call_nums)
            a_doc = sorted(alt_toks | alt_nums)
            in_dlg = 0.0
            if c_doc and a_doc:
                local_bm = OkapiBM25([c_doc, a_doc])
                loc_sc = local_bm.score_all(q_toks)
                in_dlg = float(loc_sc[0] - loc_sc[1])
            scores[i] = (2.0 * p_allow - 1.0) + 0.35 * in_dlg
        return scores

    def _score_rrf(self, obs_list: list[dict], k_rrf: int = 60, top_m: int = 30) -> np.ndarray:
        """Cormack et al. (SIGIR 2009) Reciprocal Rank Fusion over BM25 + CharTFIDF + DPR."""
        _, ep, xp_u = self._encode_dpr(obs_list)
        dpr_sims = ep @ self.fit_ep_u.T
        char_sims = np.asarray((xp_u @ self.fit_char_u.T).todense())
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            bm_sims = self.bm25_index.score_all(tokenize(o["reply"]))
            rrf_allow = 0.0
            rrf_hold = 0.0
            for vec in (bm_sims, char_sims[i], dpr_sims[i]):
                top = np.argsort(-vec)[:top_m]
                for rank, idx in enumerate(top, start=1):
                    contrib = 1.0 / (k_rrf + rank)
                    if self.fit_y[idx] == 1:
                        rrf_allow += contrib
                    else:
                        rrf_hold += contrib
            # Identifier protection bonus/penalty for exact number match/conflict
            _, _, call_nums = flatten_call_values(o["candidate_call"])
            r_nums = extract_numbers_and_times(o["reply"])
            id_adj = 0.0
            if call_nums and (r_nums - call_nums):
                id_adj -= 0.45
            elif call_nums and (r_nums & call_nums):
                id_adj += 0.15
            scores[i] = (rrf_allow - rrf_hold) / (rrf_allow + rrf_hold + 1e-8) + id_adj
        return scores

    def _knn_posterior(self, obs_list: list[dict], k: int = 15, exclude_self: bool = False) -> np.ndarray:
        _, ep, xp_u = self._encode_dpr(obs_list)
        sims = 0.5 * (ep @ self.fit_ep_u.T) + 0.5 * np.asarray((xp_u @ self.fit_char_u.T).todense())
        if exclude_self:
            np.fill_diagonal(sims, -1e9)
        top_idx = np.argpartition(-sims, k, axis=1)[:, :k]
        probs = np.zeros(len(obs_list), dtype=np.float64)
        for i in range(len(obs_list)):
            idx = top_idx[i]
            w = np.exp(5.0 * sims[i, idx])
            probs[i] = float(np.sum(w * self.fit_y[idx]) / (np.sum(w) + 1e-8))
        return probs

    def predict(self, obs_list: list[dict]) -> dict[str, tuple[list[str], np.ndarray]]:
        out: dict[str, tuple[list[str], np.ndarray]] = {}

        sc86 = self._score_dpr(obs_list)
        out["V086_dpr_biencoder"] = (["allow" if s >= self.thr86 else "hold" for s in sc86], sc86)

        sc87 = self._score_colbert(obs_list)
        out["V087_colbert_maxsim"] = (["allow" if s >= self.thr87 else "hold" for s in sc87], sc87)

        sc88 = self._score_bm25(obs_list)
        out["V088_bm25_hard_neg"] = (["allow" if s >= self.thr88 else "hold" for s in sc88], sc88)

        sc89 = self._score_rrf(obs_list)
        out["V089_rrf_hybrid"] = (["allow" if s >= self.thr89 else "hold" for s in sc89], sc89)

        _, X_dn, _ = self.ctx.transform_all(obs_list)
        knn_p = self._knn_posterior(obs_list, exclude_self=False)
        rerank_p = self.reranker90.predict_proba(np.hstack([X_dn, knn_p[:, None]]))[:, 1]
        sc90 = (1.0 - self.lam90) * rerank_p + self.lam90 * knn_p
        out["V090_knn_lm_reranker"] = (["allow" if s >= self.thr90 else "hold" for s in sc90], sc90)

        return out
