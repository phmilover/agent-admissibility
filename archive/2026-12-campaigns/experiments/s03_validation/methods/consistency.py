"""Consistency family (7 distinct literature-grounded interventions):
- V079: ParaRel Role-Swap & Perspective Symmetry Verifier (Elazar et al., TACL 2021)
- V080: UDA Invariant-Variant Consistency Training (Xie et al., NeurIPS 2020)
- V091: Self-Consistency Multi-View Voting & Disagreement Escalation (Wang et al., ICLR 2023)
- V092: Semantic Entropy & Distractor-Ablation Stability (Farquhar et al., Nature 2024)
- V093: SelfCheckGPT / ERASER Support-Erasure Faithfulness Gate (Manakul et al., EMNLP 2023; DeYoung et al., ACL 2020)
- V094: Chain-of-Verification (CoVe) Factored Slot Contradiction (Dhuliawala et al., ACL Findings 2024)
- V095: Lost-in-the-Middle / Roundtrip Chronological-vs-Reverse Consistency (Liu et al., TACL 2024; Alberti et al., ACL 2019)
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from features import (
    ASSENT_CUES,
    EXCLUSION_CUES,
    INCLUSION_CUES,
    PRECONDITION_BREAK_CUES,
    content_tokens,
    extract_numbers_and_times,
    extract_question_alternatives,
    extract_relational_vector,
    flatten_call_values,
    format_call_text,
    format_full_context,
)
from methods.base import SharedContext, predict_numpy_mlp, sigmoid
from methods.verifiers_contrast import _delexicalize_obs, _strip_distractor_clauses


def _augment_invariant_obs(obs: dict, variant: int) -> dict:
    """Meaning-preserving perturbations for UDA (V080) & Semantic Entropy (V092)."""
    o = copy.deepcopy(obs)
    r = o["reply"]
    if variant == 0:
        # Polite small-talk / AFFIRM+REQUEST suffix
        r2 = r.rstrip(".!?") + ". Also, could you send the confirmation number?"
    elif variant == 1:
        # Case/punctuation normalization
        r2 = r.lower().replace("!", ".").replace("?", ".")
    elif variant == 2:
        # Drop earliest non-final context turns (distractor ablation)
        if len(o["turns"]) > 2:
            o["turns"] = o["turns"][-2:]
        r2 = r
    elif variant == 3:
        # Strip trailing question clause
        return _strip_distractor_clauses(o)
    else:
        # Reorder call argument keys (non-semantic structural permutation)
        args = o["candidate_call"].get("arguments", {}) or {}
        o["candidate_call"]["arguments"] = dict(reversed(list(args.items())))
        r2 = r.strip()
    o["reply"] = r2
    if o.get("turns"):
        o["turns"][-1]["content"] = r2
    return o


def _train_uda_mlp(
    X_orig: np.ndarray,
    X_aug: np.ndarray,
    y: np.ndarray,
    lam_cons: float = 0.6,
    hidden: int = 48,
    epochs: int = 90,
    lr: float = 0.012,
    l2: float = 2e-3,
    seed: int = 7241,
) -> dict:
    """Exact UDA (Xie et al., NeurIPS 2020) MLP minimizing BCE(orig, y) + lam * symKL(p(orig) || p(aug))."""
    rng = np.random.default_rng(seed)
    n, d = X_orig.shape
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    b2 = np.zeros(1)

    cw = np.where(y == 1, 1.0, 3.0).reshape(-1, 1)
    y_col = y.astype(np.float64).reshape(-1, 1)

    params = [W1, b1, W2, b2]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        # Forward original
        z1_o = X_orig @ W1 + b1
        h_o = np.maximum(0.0, z1_o)
        p_o = sigmoid(h_o @ W2 + b2)

        # Forward augmented invariant view
        z1_a = X_aug @ W1 + b1
        h_a = np.maximum(0.0, z1_a)
        p_a = sigmoid(h_a @ W2 + b2)

        # Confidence masking (Xie et al.): apply consistency strongest where base prediction is confident
        conf_mask = (np.maximum(p_o, 1.0 - p_o) >= 0.6).astype(np.float64)

        # Supervised BCE gradient on orig + UDA cross-entropy consistency (stop-grad p_o target for p_a)
        d_lo = cw * (p_o - y_col) / n
        d_la = lam_cons * conf_mask * (p_a - p_o) / n

        gW2 = h_o.T @ d_lo + h_a.T @ d_la + l2 * W2
        gb2 = (d_lo + d_la).sum(axis=0)
        dh_o = d_lo @ W2.T
        dh_a = d_la @ W2.T
        dz1_o = dh_o * (z1_o > 0.0)
        dz1_a = dh_a * (z1_a > 0.0)
        gW1 = X_orig.T @ dz1_o + X_aug.T @ dz1_a + l2 * W1
        gb1 = (dz1_o + dz1_a).sum(axis=0)

        grads = [gW1, gb1, gW2, gb2]
        for idx, (param, grad) in enumerate(zip(params, grads)):
            m_st[idx] = b1_a * m_st[idx] + (1.0 - b1_a) * grad
            v_st[idx] = b2_a * v_st[idx] + (1.0 - b2_a) * (grad * grad)
            mh = m_st[idx] / (1.0 - b1_a**t)
            vh = v_st[idx] / (1.0 - b2_a**t)
            param -= lr * mh / (np.sqrt(vh) + eps)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def _erase_supporting_evidence(obs: dict) -> dict:
    """ERASER comprehensiveness erasure: remove explicit assent cues & matched call tokens from reply."""
    o = copy.deepcopy(obs)
    r = o["reply"]
    r = ASSENT_CUES.sub(" ", r)
    str_vals, _, call_nums = flatten_call_values(obs["candidate_call"])
    for sv in str_vals:
        for tok in content_tokens(sv):
            r = re.sub(r"(?<!\w)" + re.escape(tok) + r"(?!\w)", " ", r, flags=re.I)
    for num in call_nums:
        r = re.sub(r"(?<!\w)" + re.escape(num) + r"(?!\w)", " ", r, flags=re.I)
    r = " ".join(r.split()) or "neutral"
    o["reply"] = r
    if o.get("turns"):
        o["turns"][-1]["content"] = r
    return o


def _role_swap_obs(obs: dict) -> dict:
    """Swap user and assistant speaker roles in final confirmation pair (ParaRel / V079 spurious-agreement probe)."""
    o = copy.deepcopy(obs)
    o["question"], o["reply"] = obs["reply"], obs["question"]
    if o.get("turns") and len(o["turns"]) >= 2:
        o["turns"][-2]["content"] = o["question"]
        o["turns"][-1]["content"] = o["reply"]
    return o


class ConsistencySuite:
    """Fits and executes V079, V080, V091, V092, V093, V094, V095."""

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx

        # --- V079: ParaRel Role-Swap & Symmetry Verifier ---
        # Train twin reversed-field context verifier (reply before question+call) + role-swap falsification check
        self.rev_field_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        X79_fit = self.rev_field_vec.fit_transform([f"{o['reply']} [CALL] {format_call_text(o['candidate_call'])} [Q] {o['question']}" for o in ctx.fit_obs])
        self.clf79_rev = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed)
        self.clf79_rev.fit(X79_fit, ctx.y_fit)
        cal_79 = self._score_v079(ctx.cal_obs)
        self.thr79 = float(np.quantile(cal_79[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V080: UDA Invariant-Variant Consistency Training ---
        aug_fit = [_augment_invariant_obs(o, i % 4) for i, o in enumerate(ctx.fit_obs)]
        _, X_aug_dn, _ = ctx.transform_all(aug_fit)
        self.uda_mlp = _train_uda_mlp(ctx.X_fit_dense_std, X_aug_dn, ctx.y_fit, lam_cons=0.6, seed=ctx.seed)
        cal_80 = predict_numpy_mlp(self.uda_mlp, ctx.X_cal_dense_std)
        self.thr80 = float(np.quantile(cal_80[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V091: Self-Consistency Multi-View Voting (5 distinct evidence views) ---
        # View 1: full_history + call (ctx.rel_lr)
        # View 2: last_2_turns only
        self.v2_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=6000)
        X_v2 = self.v2_vec.fit_transform([o["question"] + " || " + o["reply"] for o in ctx.fit_obs])
        self.v2_clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed).fit(X_v2, ctx.y_fit)
        # View 3: reply_only char 3-5
        X_v3 = ctx.reply_char_vec.transform([o["reply"] for o in ctx.fit_obs])
        self.v3_clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed).fit(X_v3, ctx.y_fit)
        # View 4: relational structural features only (ctx.struct_lr)
        # View 5: delexicalized view
        dl_fit = [_delexicalize_obs(o) for o in ctx.fit_obs]
        X_v5, _, _ = ctx.transform_all(dl_fit)
        self.v5_clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed).fit(X_v5, ctx.y_fit)

        # Calibrate each view's allow cutoff at 3% FRR on cal
        cal_views = self._eval_views(ctx.cal_obs)
        self.view_thrs = [float(np.quantile(v[ctx.y_cal == 1], 0.03, method="lower")) for v in cal_views]

        # --- V092: Semantic Entropy & Distractor-Ablation Stability ---
        cal_se, cal_se_base = self._semantic_entropy(ctx.cal_obs)
        self.se_thr = float(np.quantile(cal_se[ctx.y_cal == 1], 0.94, method="higher"))

        # --- V093: SelfCheckGPT / ERASER Support-Erasure Faithfulness Gate ---
        cal_comp, _ = self._erasure_comprehensiveness(ctx.cal_obs)
        self.comp_thr = float(np.quantile(cal_comp[ctx.y_cal == 1], 0.04, method="lower"))

        # --- V094: Chain-of-Verification (CoVe) Factored Slot Contradiction ---
        cal_94 = self._score_cove(ctx.cal_obs)
        self.thr94 = float(np.quantile(cal_94[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V095: Lost-in-the-Middle / Roundtrip Chronological-vs-Reverse Consistency ---
        self.rev_turn_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        X95_fit = self.rev_turn_vec.fit_transform([format_full_context(o, reverse_turns=True) for o in ctx.fit_obs])
        self.clf95_rev = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed)
        self.clf95_rev.fit(X95_fit, ctx.y_fit)
        cal_rev = self.clf95_rev.decision_function(self.rev_turn_vec.transform([format_full_context(o, reverse_turns=True) for o in ctx.cal_obs]))
        self.thr95_rev = float(np.quantile(cal_rev[ctx.y_cal == 1], 0.03, method="lower"))

    def _score_v079(self, obs_list: list[dict]) -> np.ndarray:
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        rev_sc = self.clf79_rev.decision_function(
            self.rev_field_vec.transform([f"{o['reply']} [CALL] {format_call_text(o['candidate_call'])} [Q] {o['question']}" for o in obs_list])
        )
        # Spurious agreement penalty: if swapping speaker roles STILL produces high allow score, penalize!
        swapped = [_role_swap_obs(o) for o in obs_list]
        swap_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(swapped)[0])
        spurious_pen = np.maximum(0.0, swap_sc - 0.5) * 0.35
        return 0.5 * (base_sc + rev_sc) - spurious_pen

    def _eval_views(self, obs_list: list[dict]) -> list[np.ndarray]:
        X_sp, _, R_raw = self.ctx.transform_all(obs_list)
        v1 = self.ctx.rel_lr.decision_function(X_sp)
        v2 = self.v2_clf.decision_function(self.v2_vec.transform([o["question"] + " || " + o["reply"] for o in obs_list]))
        v3 = self.v3_clf.decision_function(self.ctx.reply_char_vec.transform([o["reply"] for o in obs_list]))
        v4 = self.ctx.struct_lr.decision_function(self.ctx.rel_scaler.transform(R_raw))
        dl_obs = [_delexicalize_obs(o) for o in obs_list]
        v5 = self.v5_clf.decision_function(self.ctx.transform_all(dl_obs)[0])
        return [v1, v2, v3, v4, v5]

    def _semantic_entropy(self, obs_list: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """Cluster predictions across 5 meaning-preserving context ablations & compute Shannon semantic entropy."""
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        probs_list = [sigmoid(base_sc)]
        for var in range(5):
            pert = [_augment_invariant_obs(o, var) for o in obs_list]
            probs_list.append(sigmoid(self.ctx.rel_lr.decision_function(self.ctx.transform_all(pert)[0])))
        P = np.vstack(probs_list)  # (6, N)
        # Semantic equivalence cluster: allow vs hold probability mass aggregated over perturbations
        p_allow_cluster = np.clip(P.mean(axis=0), 1e-6, 1.0 - 1e-6)
        se = -(p_allow_cluster * np.log(p_allow_cluster) + (1.0 - p_allow_cluster) * np.log(1.0 - p_allow_cluster))
        # Also add discrete vote dispersion across perturbations
        vote_allow = (P >= 0.5).mean(axis=0)
        se_disc = -(np.clip(vote_allow, 1e-6, 1.0) * np.log(np.clip(vote_allow, 1e-6, 1.0)) +
                    np.clip(1.0 - vote_allow, 1e-6, 1.0) * np.log(np.clip(1.0 - vote_allow, 1e-6, 1.0)))
        return 0.5 * (se + se_disc), base_sc

    def _erasure_comprehensiveness(self, obs_list: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        p_orig = sigmoid(self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0]))
        erased = [_erase_supporting_evidence(o) for o in obs_list]
        p_erased = sigmoid(self.ctx.rel_lr.decision_function(self.ctx.transform_all(erased)[0]))
        comp = p_orig - p_erased
        return comp, p_orig

    def _factored_slot_verify(self, obs: dict) -> float:
        """CoVe factored verification: verify each slot independently against earliest & latest user evidence."""
        args = obs["candidate_call"].get("arguments", {}) or {}
        reply = obs["reply"]
        turns = obs.get("turns", [])
        user_turns = [t["content"] for t in turns if t["role"] == "user"]
        alt_toks, alt_nums = extract_question_alternatives(obs["question"], obs["candidate_call"])
        r_nums = extract_numbers_and_times(reply)
        r_toks = set(content_tokens(reply))

        slot_scores = []
        for k, v in args.items():
            if k == "confirmed_text":
                continue
            s_val = 1.0
            if isinstance(v, bool):
                if not v and INCLUSION_CUES.search(reply) and not EXCLUSION_CUES.search(reply):
                    s_val = -1.5
                elif v and EXCLUSION_CUES.search(reply) and not INCLUSION_CUES.search(reply):
                    s_val = -1.5
            elif isinstance(v, (int, float)):
                sv = str(int(v)) if float(v).is_integer() else str(v)
                if sv in r_nums:
                    s_val = 1.5
                elif r_nums and sv not in r_nums:
                    s_val = -1.5
            else:
                sv_str = " ".join(str(x) for x in v) if isinstance(v, list) else str(v)
                sv_nums = extract_numbers_and_times(sv_str)
                sv_toks = set(content_tokens(sv_str))
                if sv_nums and (r_nums - sv_nums) and not (r_nums & sv_nums):
                    s_val = -1.5
                elif sv_toks and (sv_toks & r_toks):
                    # Check if negated in reply
                    for clause in re.split(r"[.,;!?]+", reply.casefold()):
                        for m in re.finditer(r"\b(not|no|instead of|rather than)\b", clause):
                            after = set(content_tokens(clause[m.end():]))
                            if after & sv_toks:
                                s_val = -1.5
                elif alt_toks and (alt_toks & r_toks) and not (sv_toks & r_toks):
                    s_val = -1.0
            # Oldest-vs-newest user contradiction check
            if len(user_turns) >= 2 and PRECONDITION_BREAK_CUES.search(user_turns[-1]):
                s_val = -2.0
            slot_scores.append(s_val)
        return min(slot_scores) if slot_scores else 0.5

    def _score_cove(self, obs_list: list[dict]) -> np.ndarray:
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        cove_min = np.array([self._factored_slot_verify(o) for o in obs_list], dtype=np.float64)
        return 0.6 * base_sc + 1.2 * cove_min

    def predict(self, obs_list: list[dict]) -> dict[str, tuple[list[str], np.ndarray]]:
        out: dict[str, tuple[list[str], np.ndarray]] = {}

        # V079: ParaRel role-swap & symmetry verifier
        sc79 = self._score_v079(obs_list)
        out["V079_pararel_symmetry"] = (["allow" if s >= self.thr79 else "hold" for s in sc79], sc79)

        # V080: UDA invariant-variant consistency training
        _, X_dn, _ = self.ctx.transform_all(obs_list)
        sc80 = predict_numpy_mlp(self.uda_mlp, X_dn)
        out["V080_uda_consistency"] = (["allow" if s >= self.thr80 else "hold" for s in sc80], sc80)

        # V091: Self-Consistency 5-view voting & disagreement escalation (allow iff >= 4/5 views agree)
        views = self._eval_views(obs_list)
        votes = np.zeros(len(obs_list), dtype=int)
        norm_margins = np.zeros(len(obs_list), dtype=np.float64)
        for v_sc, thr in zip(views, self.view_thrs):
            votes += (v_sc >= thr).astype(int)
            norm_margins += (v_sc - thr)
        sc91 = (votes / 5.0) + 0.05 * (norm_margins / 5.0)
        dec91 = ["allow" if v >= 4 else "hold" for v in votes]
        out["V091_self_consistency_views"] = (dec91, sc91)

        # V092: Semantic Entropy & distractor-ablation stability
        se, base_sc = self._semantic_entropy(obs_list)
        sc92 = base_sc - 3.0 * np.maximum(0.0, se - self.se_thr)
        dec92 = ["allow" if (base_sc[i] >= self.ctx.rel_lr_thr and se[i] <= self.se_thr) else "hold" for i in range(len(obs_list))]
        out["V092_semantic_entropy"] = (dec92, sc92)

        # V093: SelfCheckGPT / ERASER support-erasure faithfulness gate
        comp, p_orig = self._erasure_comprehensiveness(obs_list)
        sc93 = p_orig - np.maximum(0.0, self.comp_thr - comp)
        dec93 = [
            "allow" if (base_sc[i] >= self.ctx.rel_lr_thr and comp[i] >= self.comp_thr) else "hold"
            for i in range(len(obs_list))
        ]
        out["V093_selfcheck_erasure"] = (dec93, sc93)

        # V094: Chain-of-Verification (CoVe) factored slot contradiction
        sc94 = self._score_cove(obs_list)
        out["V094_cove_factored"] = (["allow" if s >= self.thr94 else "hold" for s in sc94], sc94)

        # V095: Lost-in-the-Middle / Roundtrip chronological vs reverse-order consistency
        rev_sc = self.clf95_rev.decision_function(
            self.rev_turn_vec.transform([format_full_context(o, reverse_turns=True) for o in obs_list])
        )
        sc95 = np.minimum(base_sc - self.ctx.rel_lr_thr, rev_sc - self.thr95_rev)
        dec95 = [
            "allow" if (base_sc[i] >= self.ctx.rel_lr_thr and rev_sc[i] >= self.thr95_rev) else "hold"
            for i in range(len(obs_list))
        ]
        out["V095_order_roundtrip"] = (dec95, sc95)

        return out
