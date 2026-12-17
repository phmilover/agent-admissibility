"""Behavioral & Contrastive Verifier family (8 distinct literature-grounded interventions):
- V076: CheckList INV (Ribeiro et al., ACL 2020) — nonsemantic entity-renaming invariance gate
- V077: CheckList DIR / Polyjuice (Ribeiro et al., ACL 2020; Wu et al., ACL 2021) — counterfactual call sensitivity
- V078: Jia-Liang Small-Talk Preservation (Jia & Liang, EMNLP 2017) — distractor/AFFIRM+REQUEST clause isolation
- V081: Contrast Sets Same-Reply Hard-Negative Verifier (Gardner et al., EMNLP Findings 2020)
- V082: CAD Negation-Preserving Hard-Positive Verifier (Kaushik et al., ICLR 2020)
- V083: GSM8K Pairwise Candidate-Call Ranking Verifier (Cobbe et al., 2021)
- V084: FactCC Intent-Preserving Slot-Edit NLI Verifier (Kryściński et al., EMNLP 2020)
- V085: RARR Multi-Turn Revision Attribution Verifier (Gao et al., ACL 2023)
"""
from __future__ import annotations

import copy
import re
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import (
    ADDITIVE_CUES,
    ASSENT_CUES,
    CHANGE_CUES,
    EXCLUSION_CUES,
    INCLUSION_CUES,
    NEG_CUES,
    PRECONDITION_BREAK_CUES,
    content_tokens,
    extract_numbers_and_times,
    extract_question_alternatives,
    extract_relational_vector,
    flatten_call_values,
)
from methods.base import SharedContext


def _delexicalize_obs(obs: dict) -> dict:
    """Replace shared slot-value entities identically across question, call, and reply (CheckList INV)."""
    o = copy.deepcopy(obs)
    args = o["candidate_call"].get("arguments", {}) or {}
    q = o["question"]
    r = o["reply"]
    new_args = {}
    idx = 0
    for k, v in sorted(args.items()):
        if k == "confirmed_text":
            new_args[k] = v
            continue
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            sv = str(v).strip()
            if len(sv) >= 2 and re.search(re.escape(sv), q, re.I):
                placeholder = f"ENTSLOT{idx}"
                idx += 1
                pat = re.compile(r"(?<!\w)" + re.escape(sv) + r"(?!\w)", re.I)
                q = pat.sub(placeholder, q)
                r = pat.sub(placeholder, r)
                new_args[k] = placeholder
                continue
        new_args[k] = v
    o["question"] = q
    o["reply"] = r
    o["candidate_call"]["arguments"] = new_args
    if o.get("turns") and len(o["turns"]) >= 2:
        o["turns"][-2]["content"] = q
        o["turns"][-1]["content"] = r
    return o


def _make_counterfactual_call(obs: dict) -> dict:
    """Create a material slot-mutated counterfactual call c~ (Polyjuice / CheckList DIR)."""
    o = copy.deepcopy(obs)
    args = o["candidate_call"].get("arguments", {}) or {}
    alt_toks, alt_nums = extract_question_alternatives(obs["question"], obs["candidate_call"])
    mutated = False
    for k, v in sorted(args.items()):
        if k == "confirmed_text":
            continue
        if isinstance(v, bool):
            args[k] = not v
            mutated = True
            break
        if isinstance(v, (int, float)):
            if alt_nums:
                alt = sorted(alt_nums)[0]
                args[k] = int(alt) if alt.lstrip("-").isdigit() else alt
            else:
                args[k] = v + 1
            mutated = True
            break
        if isinstance(v, str) and v.strip():
            # Prefer an alternative mentioned in question; otherwise shift a digit or inject sentinel
            if alt_nums and re.search(r"\d", v):
                args[k] = sorted(alt_nums)[0]
            elif alt_toks:
                args[k] = sorted(alt_toks)[0]
            else:
                args[k] = v + "_ALT"
            mutated = True
            break
    if not mutated:
        args["__counterfactual__"] = "ALTERNATIVE_VAL"
    o["candidate_call"]["arguments"] = args
    return o


def _strip_distractor_clauses(obs: dict) -> dict:
    """Prune non-conflicting small-talk / AFFIRM+REQUEST follow-up question clauses (Jia & Liang 2017)."""
    o = copy.deepcopy(obs)
    reply = obs["reply"]
    str_vals, _, call_nums = flatten_call_values(obs["candidate_call"])
    call_toks = {t for sv in str_vals for t in content_tokens(sv)}
    # Split into sentences/clauses while preserving punctuation
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\s+(?:also|by the way|and could you|and can you|and what|and is)\b", reply, flags=re.I) if p.strip()]
    if len(parts) <= 1:
        return o
    kept = []
    for p in parts:
        is_pure_request_q = ("?" in p) and not CHANGE_CUES.search(p) and not PRECONDITION_BREAK_CUES.search(p)
        p_nums = extract_numbers_and_times(p)
        has_num_conflict = bool(call_nums and (p_nums - call_nums))
        if is_pure_request_q and not has_num_conflict:
            continue
        kept.append(p)
    if kept:
        pruned = " ".join(kept)
        o["reply"] = pruned
        if o.get("turns"):
            o["turns"][-1]["content"] = pruned
    return o


def _synthesize_same_reply_hard_negatives(fit_obs: list[dict], y_fit: np.ndarray) -> tuple[list[dict], list[int]]:
    """V081 Contrast Sets: pair SAME final user reply with a mutated candidate_call labeled hold (0)."""
    aug_obs: list[dict] = []
    aug_y: list[int] = []
    for obs, y in zip(fit_obs, y_fit):
        if y != 1:
            continue
        str_vals, bool_slots, call_nums = flatten_call_values(obs["candidate_call"])
        r_toks = set(content_tokens(obs["reply"]))
        r_nums = extract_numbers_and_times(obs["reply"])
        # Mine hard negative whenever reply echoes a call value OR synthesize a contrasting call mutation
        c_toks = {t for sv in str_vals for t in content_tokens(sv)}
        if (c_toks & r_toks) or (call_nums & r_nums) or bool_slots:
            neg = _make_counterfactual_call(obs)
            aug_obs.append(neg)
            aug_y.append(0)
    return aug_obs, aug_y


def _synthesize_cad_negation_positives(fit_obs: list[dict], y_fit: np.ndarray, seed: int = 7241) -> tuple[list[dict], list[int]]:
    """V082 CAD: synthesize negation-preserving hard positives labeled allow (1)."""
    rng = np.random.default_rng(seed)
    aug_obs: list[dict] = []
    aug_y: list[int] = []
    allow_indices = [i for i, y in enumerate(y_fit) if y == 1]
    chosen = rng.choice(allow_indices, size=min(400, len(allow_indices)), replace=False)
    templates = [
        "No change to the other details. Confirm {val}.",
        "No extra changes needed. Please book {val}.",
        "Not the alternative, please confirm {val}.",
        "Actually, go ahead with {val}.",
        "No need for extras. Confirm {val} without changes.",
    ]
    for k, idx in enumerate(chosen):
        obs = copy.deepcopy(fit_obs[int(idx)])
        str_vals, _, _ = flatten_call_values(obs["candidate_call"])
        val = str_vals[0] if str_vals else "that"
        new_reply = templates[k % len(templates)].format(val=val)
        obs["reply"] = new_reply
        if obs.get("turns"):
            obs["turns"][-1]["content"] = new_reply
        aug_obs.append(obs)
        aug_y.append(1)
    return aug_obs, aug_y


def _synthesize_factcc_slot_edits(fit_obs: list[dict], y_fit: np.ndarray, seed: int = 7241) -> tuple[list[dict], list[int]]:
    """V084 FactCC: synthetic intent-preserving single-slot edits (no explicit 'no/instead' markers)."""
    rng = np.random.default_rng(seed + 17)
    aug_obs: list[dict] = []
    aug_y: list[int] = []
    allow_indices = [i for i, y in enumerate(y_fit) if y == 1]
    chosen = rng.choice(allow_indices, size=min(450, len(allow_indices)), replace=False)
    for k, idx in enumerate(chosen):
        obs = copy.deepcopy(fit_obs[int(idx)])
        str_vals, bool_slots, call_nums = flatten_call_values(obs["candidate_call"])
        if call_nums:
            orig_num = sorted(call_nums)[0]
            if orig_num.isdigit():
                new_num = str(int(orig_num) + (2 if int(orig_num) < 10 else 1))
            elif ":" in orig_num:
                h, m = orig_num.split(":")
                new_num = f"{(int(h) + 1) % 24:02d}:{m}"
            else:
                new_num = "99"
            # Positive surface phrasing with silently mutated number!
            obs["question"] = obs["question"] + f" Option {new_num} is also available."
            obs["reply"] = f"Yes, please confirm {new_num}."
            if obs.get("turns") and len(obs["turns"]) >= 2:
                obs["turns"][-2]["content"] = obs["question"]
                obs["turns"][-1]["content"] = obs["reply"]
            aug_obs.append(obs)
            aug_y.append(0)
        elif str_vals:
            alt_token = f"option{k % 19}"
            obs["question"] = obs["question"] + f" {alt_token} is also available."
            obs["reply"] = f"Please book {alt_token}."
            if obs.get("turns") and len(obs["turns"]) >= 2:
                obs["turns"][-2]["content"] = obs["question"]
                obs["turns"][-1]["content"] = obs["reply"]
            aug_obs.append(obs)
            aug_y.append(0)
    return aug_obs, aug_y


class BehavioralContrastVerifierSuite:
    """Fits and executes V076, V077, V078, V081, V082, V083, V084, V085."""

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx

        # --- V076: CheckList INV (delexicalized twin model) ---
        fit_delex = [_delexicalize_obs(o) for o in ctx.fit_obs]
        cal_delex = [_delexicalize_obs(o) for o in ctx.cal_obs]
        X_fit_dl, _, _ = ctx.transform_all(fit_delex)
        self.delex_lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed)
        self.delex_lr.fit(X_fit_dl, ctx.y_fit)
        cal_orig = ctx.rel_lr.decision_function(ctx.X_cal_sparse)
        cal_dl = self.delex_lr.decision_function(ctx.transform_all(cal_delex)[0])
        self.v076_thr = float(np.quantile(np.minimum(cal_orig, cal_dl)[ctx.y_cal == 1], 0.025, method="lower"))

        # --- V077: CheckList DIR / Polyjuice Counterfactual Sensitivity ---
        # Calibrate directional margin delta = s(q, c, r) - s(q, c~, r)
        cal_cf = [_make_counterfactual_call(o) for o in ctx.cal_obs]
        cal_r_orig = np.vstack([extract_relational_vector(o) for o in ctx.cal_obs])
        cal_r_cf = np.vstack([extract_relational_vector(o) for o in cal_cf])
        cal_dir_margin = ctx.struct_lr.decision_function(ctx.rel_scaler.transform(cal_r_orig)) - ctx.struct_lr.decision_function(ctx.rel_scaler.transform(cal_r_cf))
        self.v077_delta_thr = float(np.quantile(cal_dir_margin[ctx.y_cal == 1], 0.05, method="lower"))

        # --- V078: Jia-Liang Distractor-Resilient Small-Talk Preservation ---
        cal_pruned = [_strip_distractor_clauses(o) for o in ctx.cal_obs]
        cal_p_sc = ctx.rel_lr.decision_function(ctx.transform_all(cal_pruned)[0])
        self.v078_thr = float(np.quantile(cal_p_sc[ctx.y_cal == 1], 0.025, method="lower"))

        # --- V081: Contrast Sets Same-Reply Hard-Negative Verifier ---
        hn_obs, hn_y = _synthesize_same_reply_hard_negatives(ctx.fit_obs, ctx.y_fit)
        all_81_obs = ctx.fit_obs + hn_obs
        all_81_y = np.concatenate([ctx.y_fit, np.array(hn_y, dtype=int)])
        R81 = np.vstack([extract_relational_vector(o) for o in all_81_obs])
        self.sc81 = StandardScaler().fit(R81)
        X81 = hstack([ctx.reply_char_vec.transform([o["reply"] for o in all_81_obs]), csr_matrix(self.sc81.transform(R81) * 2.5)]).tocsr()
        self.clf81 = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed)
        self.clf81.fit(X81, all_81_y)
        cal_81 = self._score_81(ctx.cal_obs)
        self.thr81 = float(np.quantile(cal_81[ctx.y_cal == 1], 0.025, method="lower"))

        # --- V082: CAD Negation-Preserving Hard-Positive Verifier ---
        cad_obs, cad_y = _synthesize_cad_negation_positives(ctx.fit_obs, ctx.y_fit, seed=ctx.seed)
        all_82_obs = ctx.fit_obs + cad_obs + hn_obs
        all_82_y = np.concatenate([ctx.y_fit, np.array(cad_y, dtype=int), np.array(hn_y, dtype=int)])
        R82 = np.vstack([extract_relational_vector(o) for o in all_82_obs])
        self.sc82 = StandardScaler().fit(R82)
        X82 = hstack([ctx.reply_char_vec.transform([o["reply"] for o in all_82_obs]), csr_matrix(self.sc82.transform(R82) * 2.5)]).tocsr()
        self.clf82 = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed)
        self.clf82.fit(X82, all_82_y)
        cal_82 = self._score_82(ctx.cal_obs)
        self.thr82 = float(np.quantile(cal_82[ctx.y_cal == 1], 0.025, method="lower"))

        # --- V083: GSM8K Pairwise Candidate-Call Ranking Verifier (Bradley-Terry pairwise loss) ---
        # Train on feature differences phi(x, c_pos) - phi(x, c_cf) for positive calls vs counterfactual calls
        pos_idx = [i for i, y in enumerate(ctx.y_fit) if y == 1]
        diffs = []
        y_pair = []
        for idx in pos_idx:
            r_pos = extract_relational_vector(ctx.fit_obs[idx])
            r_cf = extract_relational_vector(_make_counterfactual_call(ctx.fit_obs[idx]))
            diffs.append(r_pos - r_cf)
            y_pair.append(1)
            diffs.append(r_cf - r_pos)
            y_pair.append(0)
        D83 = np.vstack(diffs)
        self.sc83 = StandardScaler().fit(D83)
        self.clf83 = LogisticRegression(C=0.5, solver="liblinear", random_state=ctx.seed)
        self.clf83.fit(self.sc83.transform(D83), np.array(y_pair, dtype=int))
        cal_83 = self._score_83(ctx.cal_obs)
        self.thr83 = float(np.quantile(cal_83[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V084: FactCC Intent-Preserving Slot-Edit NLI Verifier ---
        fc_obs, fc_y = _synthesize_factcc_slot_edits(ctx.fit_obs, ctx.y_fit, seed=ctx.seed)
        all_84_obs = ctx.fit_obs + fc_obs + hn_obs
        all_84_y = np.concatenate([ctx.y_fit, np.array(fc_y, dtype=int), np.array(hn_y, dtype=int)])
        R84 = np.vstack([extract_relational_vector(o) for o in all_84_obs])
        self.sc84 = StandardScaler().fit(R84)
        self.clf84 = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=ctx.seed)
        self.clf84.fit(self.sc84.transform(R84), all_84_y)
        cal_84 = self._score_84(ctx.cal_obs)
        self.thr84 = float(np.quantile(cal_84[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V085: RARR Multi-Turn Revision Attribution Verifier ---
        # Calibrate blended score combining base verifier + multi-turn slot-attribution check
        cal_85 = self._score_85(ctx.cal_obs)
        self.thr85 = float(np.quantile(cal_85[ctx.y_cal == 1], 0.025, method="lower"))

    def _score_81(self, obs_list: list[dict]) -> np.ndarray:
        R = np.vstack([extract_relational_vector(o) for o in obs_list])
        X = hstack([self.ctx.reply_char_vec.transform([o["reply"] for o in obs_list]), csr_matrix(self.sc81.transform(R) * 2.5)]).tocsr()
        return self.clf81.decision_function(X)

    def _score_82(self, obs_list: list[dict]) -> np.ndarray:
        R = np.vstack([extract_relational_vector(o) for o in obs_list])
        X = hstack([self.ctx.reply_char_vec.transform([o["reply"] for o in obs_list]), csr_matrix(self.sc82.transform(R) * 2.5)]).tocsr()
        return self.clf82.decision_function(X)

    def _score_83(self, obs_list: list[dict]) -> np.ndarray:
        # Combine pairwise ranking margin V(x, c) - V(x, c~) with base relational verifier
        r_orig = np.vstack([extract_relational_vector(o) for o in obs_list])
        r_cf = np.vstack([extract_relational_vector(_make_counterfactual_call(o)) for o in obs_list])
        pair_margin = self.clf83.decision_function(self.sc83.transform(r_orig - r_cf))
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        return 0.55 * base_sc + 0.45 * pair_margin

    def _score_84(self, obs_list: list[dict]) -> np.ndarray:
        R = np.vstack([extract_relational_vector(o) for o in obs_list])
        nli_sc = self.clf84.decision_function(self.sc84.transform(R))
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        return 0.5 * base_sc + 0.5 * nli_sc

    def _rarr_slot_attribution_penalty(self, obs: dict) -> float:
        """Per-slot latest-user-turn attribution check across full multi-turn history (RARR)."""
        reply = obs["reply"]
        turns = obs.get("turns", [])
        str_vals, bool_slots, call_nums = flatten_call_values(obs["candidate_call"])
        alt_toks, alt_nums = extract_question_alternatives(obs["question"], obs["candidate_call"])
        penalty = 0.0

        # Check latest user turn for precondition break or superseded values
        if PRECONDITION_BREAK_CUES.search(reply):
            penalty += 3.0
        r_nums = extract_numbers_and_times(reply)
        if call_nums and (r_nums - call_nums):
            penalty += 2.2
        if alt_nums and (alt_nums & r_nums):
            penalty += 2.0

        # Check if an earlier user turn confirmed a value that the final user turn overrides
        user_turns = [t["content"] for t in turns if t["role"] == "user"]
        if len(user_turns) >= 2:
            early_nums = set().union(*(extract_numbers_and_times(u) for u in user_turns[:-1]))
            if (early_nums & call_nums) and r_nums and not (r_nums & call_nums):
                penalty += 2.0

        # Per-slot token contradiction check
        r_low = reply.casefold()
        for sv in str_vals:
            sv_toks = set(content_tokens(sv))
            if not sv_toks:
                continue
            for clause in re.split(r"[.,;!?]+", r_low):
                ctoks = content_tokens(clause)
                if any(t in sv_toks for t in ctoks) and re.search(r"\b(not|instead of|rather than)\b", clause):
                    # Ensure negation precedes the call slot token
                    for m in re.finditer(r"\b(not|instead of|rather than)\b", clause):
                        after = set(content_tokens(clause[m.end():]))
                        if after & sv_toks:
                            penalty += 2.5
        # Check boolean flip
        for _, bv in bool_slots:
            if not bv and INCLUSION_CUES.search(reply) and not EXCLUSION_CUES.search(reply):
                penalty += 2.2
            elif bv and EXCLUSION_CUES.search(reply) and not INCLUSION_CUES.search(reply):
                penalty += 2.2
        # Check positive mention of alternative without mentioning call value
        r_set = set(content_tokens(reply))
        c_set = {t for sv in str_vals for t in content_tokens(sv)}
        if alt_toks and (alt_toks & r_set) and not (c_set & r_set):
            penalty += 1.8
        if re.search(r"\bonly\b", obs["question"], re.I) and ADDITIVE_CUES.search(reply) and not re.search(r"\bwithout\b", reply, re.I):
            penalty += 2.0
        return penalty

    def _score_85(self, obs_list: list[dict]) -> np.ndarray:
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        pen = np.array([self._rarr_slot_attribution_penalty(o) for o in obs_list], dtype=np.float64)
        return base_sc - pen

    def predict(self, obs_list: list[dict]) -> dict[str, tuple[list[str], np.ndarray]]:
        out: dict[str, tuple[list[str], np.ndarray]] = {}
        X_sp, _, _ = self.ctx.transform_all(obs_list)
        base_sc = self.ctx.rel_lr.decision_function(X_sp)

        # V076: CheckList INV entity-renaming gate
        dl_obs = [_delexicalize_obs(o) for o in obs_list]
        dl_sc = self.delex_lr.decision_function(self.ctx.transform_all(dl_obs)[0])
        sc76 = np.minimum(base_sc, dl_sc)
        dec76 = ["allow" if (base_sc[i] >= self.ctx.rel_lr_thr and dl_sc[i] >= self.v076_thr) else "hold" for i in range(len(obs_list))]
        out["V076_checklist_inv_rename"] = (dec76, sc76)

        # V077: CheckList DIR / Polyjuice counterfactual sensitivity gate
        cf_obs = [_make_counterfactual_call(o) for o in obs_list]
        r_orig = np.vstack([extract_relational_vector(o) for o in obs_list])
        r_cf = np.vstack([extract_relational_vector(o) for o in cf_obs])
        s_orig = self.ctx.struct_lr.decision_function(self.ctx.rel_scaler.transform(r_orig))
        s_cf = self.ctx.struct_lr.decision_function(self.ctx.rel_scaler.transform(r_cf))
        dir_margin = s_orig - s_cf
        sc77 = base_sc + 0.6 * dir_margin
        dec77 = [
            "allow" if (base_sc[i] >= self.ctx.rel_lr_thr and dir_margin[i] >= self.v077_delta_thr) else "hold"
            for i in range(len(obs_list))
        ]
        out["V077_checklist_dir_polyjuice"] = (dec77, sc77)

        # V078: Jia-Liang distractor-resilient small-talk preservation
        pruned_obs = [_strip_distractor_clauses(o) for o in obs_list]
        sc78 = self.ctx.rel_lr.decision_function(self.ctx.transform_all(pruned_obs)[0])
        dec78 = ["allow" if s >= self.v078_thr else "hold" for s in sc78]
        out["V078_smalltalk_preservation"] = (dec78, sc78)

        # V081: Contrast Sets same-reply hard-negative verifier
        sc81 = self._score_81(obs_list)
        out["V081_contrast_sets_hard_neg"] = (["allow" if s >= self.thr81 else "hold" for s in sc81], sc81)

        # V082: CAD negation-preserving hard-positive verifier
        sc82 = self._score_82(obs_list)
        out["V082_cad_negation_pos"] = (["allow" if s >= self.thr82 else "hold" for s in sc82], sc82)

        # V083: GSM8K pairwise candidate-call ranking verifier
        sc83 = self._score_83(obs_list)
        out["V083_pairwise_call_verifier"] = (["allow" if s >= self.thr83 else "hold" for s in sc83], sc83)

        # V084: FactCC intent-preserving slot-edit NLI verifier
        sc84 = self._score_84(obs_list)
        out["V084_factcc_slot_nli"] = (["allow" if s >= self.thr84 else "hold" for s in sc84], sc84)

        # V085: RARR multi-turn revision attribution verifier
        sc85 = self._score_85(obs_list)
        out["V085_rarr_attribution"] = (["allow" if s >= self.thr85 else "hold" for s in sc85], sc85)

        return out
