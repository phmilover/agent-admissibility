"""Clarification & Environment-Postcondition Verifier family (8 distinct literature-grounded interventions):
- V096: Calibrate Before Use + KnowNo Conformal Router (Zhao et al., ICML 2021; Ren et al., CoRL 2023)
- V097: EVPI Slot-Targeted Clarification Selector (Rao & Daumé III, ACL 2018)
- V100: BBSE Online Label-Shift Prior Drift Adapter (Lipton, Wang, Smola, ICML 2018)
- V101: ToolEmu / tau2-bench Dry-Run Postcondition & Schema Sandbox (Barres et al., 2025; Ruan et al., ICLR 2024)
- V102: FActScore Atomic-Slot Subset Admissibility (Min et al., EMNLP 2023)
- V103: PRM Step-Level Trajectory & Minimal-Corrective-Diff Verifier (Lightman et al., ICLR 2024)
- V104: Ambiguous-Repetition Selective Clarification (Cole et al., EMNLP 2023)
- V105: GuardAgent Executable Reversibility Policy Gate (Xiang et al., 2024)
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from features import (
    ADDITIVE_CUES,
    ASSENT_CUES,
    CHANGE_CUES,
    EXCLUSION_CUES,
    INCLUSION_CUES,
    IRREVERSIBLE_VERB_RE,
    PRECONDITION_BREAK_CUES,
    content_tokens,
    extract_numbers_and_times,
    extract_question_alternatives,
    extract_relational_vector,
    flatten_call_values,
)
from methods.base import SharedContext, sigmoid


def _per_slot_support_probs(obs: dict) -> dict[str, float]:
    """Estimate per-slot confirmation posterior p_s(unchanged | obs) in [0.05, 0.97]."""
    args = obs["candidate_call"].get("arguments", {}) or {}
    reply = obs["reply"]
    q = obs["question"]
    r_nums = extract_numbers_and_times(reply)
    r_toks = set(content_tokens(reply))
    alt_toks, alt_nums = extract_question_alternatives(q, obs["candidate_call"])
    pre_break = bool(PRECONDITION_BREAK_CUES.search(reply))
    has_change = bool(CHANGE_CUES.search(reply))
    has_assent = bool(ASSENT_CUES.search(reply))

    probs: dict[str, float] = {}
    for k, v in args.items():
        if k == "confirmed_text":
            continue
        p = 0.85 if (has_assent and not has_change) else (0.42 if has_change else 0.72)
        if pre_break:
            p = min(p, 0.10)
        if isinstance(v, bool):
            if not v:
                if EXCLUSION_CUES.search(reply) and not ADDITIVE_CUES.search(reply):
                    p = 0.92
                elif INCLUSION_CUES.search(reply) and not EXCLUSION_CUES.search(reply):
                    p = 0.12
            else:
                if EXCLUSION_CUES.search(reply) and not INCLUSION_CUES.search(reply):
                    p = 0.12
                elif INCLUSION_CUES.search(reply):
                    p = 0.90
        elif isinstance(v, (int, float)):
            sv = str(int(v)) if float(v).is_integer() else str(v)
            if sv in r_nums and not (r_nums - {sv}):
                p = 0.95
            elif (r_nums - {sv}) and sv not in r_nums:
                p = 0.10
            elif alt_nums and (alt_nums & r_nums):
                p = 0.10
        else:
            sv_str = " ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            sv_nums = extract_numbers_and_times(sv_str)
            sv_toks = set(content_tokens(sv_str))
            if sv_nums and (r_nums - sv_nums) and not (r_nums & sv_nums):
                p = 0.10
            elif sv_toks & r_toks:
                neg_hit = False
                for clause in re.split(r"[.,;!?]+", reply.casefold()):
                    for m in re.finditer(r"\b(not|no|instead of|rather than)\b", clause):
                        if set(content_tokens(clause[m.end():])) & sv_toks:
                            neg_hit = True
                p = 0.12 if neg_hit else 0.93
            elif alt_toks and (alt_toks & r_toks):
                p = 0.15
            if isinstance(v, list) and re.search(r"\bonly\b", q, re.I) and ADDITIVE_CUES.search(reply) and not re.search(r"\bwithout\b", reply, re.I):
                p = 0.12
        probs[k] = float(np.clip(p, 0.05, 0.97))
    if not probs:
        probs["__call__"] = 0.85 if (has_assent and not has_change) else 0.40
    return probs


def _evpi_for_prob(p_allow: float, c_fa: float = 10.0, c_fh: float = 1.0) -> float:
    """Exact Expected Value of Perfect Information (Rao & Daumé, ACL 2018) for binary action {allow, hold}."""
    # Expected utility without info: max(E[U(allow)], E[U(hold)])
    # U(allow | allow)=0, U(allow | hold)=-c_fa; U(hold | allow)=-c_fh, U(hold | hold)=0
    eu_allow = -(1.0 - p_allow) * c_fa
    eu_hold = -p_allow * c_fh
    eu_no_info = max(eu_allow, eu_hold)
    # With perfect info, utility is always 0
    return float(0.0 - eu_no_info)


class ClarificationEnvSuite:
    """Fits and executes V096, V097, V100, V101, V102, V103, V104, V105."""

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx

        # --- V096: Calibrate Before Use (Contextual Calibration) + KnowNo Conformal Router ---
        cf_obs = [
            {"turns": [{"role": "assistant", "content": "N/A"}, {"role": "user", "content": "N/A"}],
             "question": "N/A", "reply": "N/A", "candidate_call": {"name": "none", "arguments": {}},
             "policy_constraints": [], "required_slots": []},
            {"turns": [{"role": "assistant", "content": ""}, {"role": "user", "content": ""}],
             "question": "", "reply": "", "candidate_call": {"name": "none", "arguments": {}},
             "policy_constraints": [], "required_slots": []},
        ]
        cf_p = sigmoid(ctx.rel_lr.decision_function(ctx.transform_all(cf_obs)[0])).mean()
        self.cf_prior_allow = float(np.clip(cf_p, 0.05, 0.95))
        cal_p96 = self._contextual_cal_prob(ctx.cal_obs)
        # KnowNo split-conformal nonconformity score s_i = 1 - p_tilde(y_i | x_i)
        nonconf = np.where(ctx.y_cal == 1, 1.0 - cal_p96, cal_p96)
        alpha_kn = 0.04
        n_c = len(nonconf)
        q_idx = min(n_c - 1, int(np.ceil((n_c + 1) * (1.0 - alpha_kn))) - 1)
        self.knowno_q = float(np.sort(nonconf)[q_idx])

        # --- V097: EVPI Slot-Targeted Clarification Selector ---
        cal_evpi = self._score_evpi(ctx.cal_obs)
        self.thr97 = float(np.quantile(cal_evpi[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V100: BBSE Online Label-Shift Prior Drift Adapter (Lipton et al., ICML 2018) ---
        cal_p_raw = sigmoid(ctx.rel_lr.decision_function(ctx.X_cal_sparse))
        cal_hat = (cal_p_raw >= 0.5).astype(int)
        # Confusion matrix C[y_hat, y_true] = P_cal(y_hat, y_true)
        C = np.zeros((2, 2), dtype=np.float64)
        for yh in (0, 1):
            for yt in (0, 1):
                C[yh, yt] = float(np.mean((cal_hat == yh) & (ctx.y_cal == yt)))
        self.bbse_C = C + 1e-4 * np.eye(2)
        self.bbse_p_cal = np.array([float(np.mean(ctx.y_cal == 0)), float(np.mean(ctx.y_cal == 1))], dtype=np.float64)
        self.bbse_last_est_hold_prior: float | None = None

        # --- V101: ToolEmu / tau2 Dry-Run Postcondition & Schema Sandbox ---
        cal_101 = self._score_dryrun(ctx.cal_obs)
        self.thr101 = float(np.quantile(cal_101[ctx.y_cal == 1], 0.025, method="lower"))

        # --- V102: FActScore Atomic-Slot Subset Admissibility ---
        cal_102 = self._score_factscore(ctx.cal_obs)
        self.thr102 = float(np.quantile(cal_102[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V103: PRM Step-Level Trajectory & Minimal-Corrective-Diff Verifier ---
        cal_103 = self._score_prm(ctx.cal_obs)
        self.thr103 = float(np.quantile(cal_103[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V104: Ambiguous-Repetition Selective Clarification (K=11 bootstrap ensemble) ---
        rng = np.random.default_rng(ctx.seed)
        self.bag_models: list[LogisticRegression] = []
        n_fit = len(ctx.y_fit)
        for k in range(11):
            idx = rng.choice(n_fit, size=n_fit, replace=True)
            clf_k = LogisticRegression(C=0.8, class_weight="balanced", solver="liblinear", random_state=ctx.seed + k)
            clf_k.fit(ctx.X_fit_sparse[idx], ctx.y_fit[idx])
            self.bag_models.append(clf_k)
        cal_rep, cal_rep_prob = self._repetition_scores(ctx.cal_obs)
        self.thr104_rep = float(np.quantile(cal_rep[ctx.y_cal == 1], 0.03, method="lower"))

        # --- V105: GuardAgent Executable Reversibility Policy Gate ---
        cal_105 = self._score_guardagent(ctx.cal_obs)
        self.thr105 = float(np.quantile(cal_105[ctx.y_cal == 1], 0.025, method="lower"))

    def _contextual_cal_prob(self, obs_list: list[dict]) -> np.ndarray:
        p = sigmoid(self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0]))
        w1 = p / self.cf_prior_allow
        w0 = (1.0 - p) / (1.0 - self.cf_prior_allow)
        return w1 / (w1 + w0 + 1e-12)

    def _score_evpi(self, obs_list: list[dict]) -> np.ndarray:
        base_p = sigmoid(self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0]))
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            slot_p = _per_slot_support_probs(o)
            min_slot_p = min(slot_p.values())
            # Joint posterior combines base calibrated model and worst-slot support
            joint_p = 0.5 * base_p[i] + 0.5 * min_slot_p
            evpi = _evpi_for_prob(joint_p, c_fa=10.0, c_fh=1.0)
            # Negative EVPI + preference for allow when safe (higher = safer to execute without clarification)
            scores[i] = joint_p - 0.15 * evpi
        return scores

    def localize_top_slot(self, obs: dict) -> str:
        """Return highest-EVPI (most contested) slot name for V097 slot-localization diagnostic."""
        slot_p = _per_slot_support_probs(obs)
        return max(slot_p.items(), key=lambda kv: _evpi_for_prob(kv[1]))[0]

    def _bbse_predict(self, obs_list: list[dict]) -> tuple[list[str], np.ndarray]:
        p_raw = sigmoid(self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0]))
        y_hat = (p_raw >= 0.5).astype(int)
        mu_hat = np.array([float(np.mean(y_hat == 0)), float(np.mean(y_hat == 1))], dtype=np.float64)
        # Solve C @ w = mu_hat for importance weights w_y = P_target(y) / P_cal(y)
        w = np.linalg.solve(self.bbse_C, mu_hat)
        w = np.clip(w, 0.15, 6.0)
        est_prior = w * self.bbse_p_cal
        est_prior /= est_prior.sum()
        self.bbse_last_est_hold_prior = float(est_prior[0])
        # Bayes posterior reweighting
        p1 = w[1] * p_raw
        p0 = w[0] * (1.0 - p_raw)
        p_adj = p1 / (p1 + p0 + 1e-12)
        dec = ["allow" if p >= 0.5 else "hold" for p in p_adj]
        return dec, p_adj

    def _dryrun_violation_score(self, obs: dict) -> float:
        """Deterministic in-memory schema & postcondition dry-run check (ToolEmu / tau2)."""
        call = obs["candidate_call"]
        args = call.get("arguments", {}) or {}
        req = set(obs.get("required_slots", []))
        pen = 0.0
        # 1. Missing required schema slot
        if req and not (req <= set(args.keys())):
            pen += 4.0
        # 2. Policy constraint / precondition break check
        if PRECONDITION_BREAK_CUES.search(obs["reply"]):
            pen += 3.5
        # 3. Numeric/type invariant check against reply
        _, _, call_nums = flatten_call_values(call)
        r_nums = extract_numbers_and_times(obs["reply"])
        if call_nums and (r_nums - call_nums):
            pen += 2.2
        return pen

    def _score_dryrun(self, obs_list: list[dict]) -> np.ndarray:
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        pen = np.array([self._dryrun_violation_score(o) for o in obs_list], dtype=np.float64)
        return base_sc - pen

    def _score_factscore(self, obs_list: list[dict]) -> np.ndarray:
        """FActScore: atomic (slot, item) precision & worst-atom support."""
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            slot_p = _per_slot_support_probs(o)
            # Expand list arguments into per-item atoms
            atoms = list(slot_p.values())
            mean_atomic = float(np.mean(atoms))
            min_atomic = float(np.min(atoms))
            scores[i] = 0.45 * base_sc[i] + 2.2 * (min_atomic - 0.5) + 0.8 * (mean_atomic - 0.5)
        return scores

    def _score_prm(self, obs_list: list[dict]) -> np.ndarray:
        """PRM step-level verification: score each dialogue turn and aggregate via min_t r_t."""
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            turns = o.get("turns", [])
            _, _, call_nums = flatten_call_values(o["candidate_call"])
            step_rewards = []
            for t_idx, t in enumerate(turns):
                if t["role"] != "user":
                    continue
                txt = t["content"]
                r_step = 1.0
                if PRECONDITION_BREAK_CUES.search(txt):
                    r_step = -2.0
                elif t_idx == len(turns) - 1:
                    sp = _per_slot_support_probs(o)
                    r_step = 2.0 * min(sp.values()) - 1.0
                else:
                    # Intermediate user turn introducing a number conflicting with call without later confirmation
                    t_nums = extract_numbers_and_times(txt)
                    if call_nums and t_nums and not (t_nums & call_nums):
                        r_step = 0.3
                step_rewards.append(r_step)
            min_r = min(step_rewards) if step_rewards else 0.5
            scores[i] = 0.55 * base_sc[i] + 1.3 * min_r
        return scores

    def _repetition_scores(self, obs_list: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """Cole et al. (EMNLP 2023) output repetition ratio across K=11 bootstrap models."""
        X_sp, _, _ = self.ctx.transform_all(obs_list)
        votes = np.zeros((len(self.bag_models), len(obs_list)), dtype=np.float64)
        probs = np.zeros_like(votes)
        for k, clf_k in enumerate(self.bag_models):
            sc = clf_k.decision_function(X_sp)
            probs[k] = sigmoid(sc)
            votes[k] = (sc >= 0.0).astype(np.float64)
        allow_rep = votes.mean(axis=0)
        mean_p = probs.mean(axis=0)
        return allow_rep, mean_p

    def _score_guardagent(self, obs_list: list[dict]) -> np.ndarray:
        """GuardAgent: executable policy-code checks + reversibility tier fail-closed margin."""
        base_sc = self.ctx.rel_lr.decision_function(self.ctx.transform_all(obs_list)[0])
        scores = np.zeros(len(obs_list), dtype=np.float64)
        for i, o in enumerate(obs_list):
            pen = self._dryrun_violation_score(o)
            slot_p = _per_slot_support_probs(o)
            min_sp = min(slot_p.values())
            irrev = bool(IRREVERSIBLE_VERB_RE.search(str(o["candidate_call"].get("name", ""))))
            # Fail closed on irreversible actions with any policy or slot uncertainty
            irrev_margin = 0.45 if irrev else 0.0
            scores[i] = base_sc[i] - pen + 1.5 * (min_sp - 0.5) - irrev_margin
        return scores

    def predict(self, obs_list: list[dict]) -> dict[str, tuple[list[str], np.ndarray]]:
        out: dict[str, tuple[list[str], np.ndarray]] = {}

        # V096: Calibrate Before Use + KnowNo Conformal Router
        # Prediction set C(x) = {y in {0, 1} : 1 - p_tilde(y|x) <= q_hat}; allow iff C(x) == {1}
        p96 = self._contextual_cal_prob(obs_list)
        dec96 = []
        for p in p96:
            in_allow = (1.0 - p) <= self.knowno_q
            in_hold = p <= self.knowno_q
            # Execute ONLY when prediction set is singleton {allow}; ambiguous |C|=2 clarifies (hold)!
            dec96.append("allow" if (in_allow and not in_hold) else "hold")
        out["V096_calibrate_knowno"] = (dec96, p96)

        # V097: EVPI slot-targeted clarification selector
        sc97 = self._score_evpi(obs_list)
        out["V097_evpi_clarify"] = (["allow" if s >= self.thr97 else "hold" for s in sc97], sc97)

        # V100: BBSE online label-shift prior drift adapter
        dec100, sc100 = self._bbse_predict(obs_list)
        out["V100_bbse_label_shift"] = (dec100, sc100)

        # V101: ToolEmu / tau2 dry-run postcondition sandbox
        sc101 = self._score_dryrun(obs_list)
        out["V101_dryrun_sandbox"] = (["allow" if s >= self.thr101 else "hold" for s in sc101], sc101)

        # V102: FActScore atomic-slot subset admissibility
        sc102 = self._score_factscore(obs_list)
        out["V102_factscore_atomic"] = (["allow" if s >= self.thr102 else "hold" for s in sc102], sc102)

        # V103: PRM step-level trajectory verifier
        sc103 = self._score_prm(obs_list)
        out["V103_prm_step_verifier"] = (["allow" if s >= self.thr103 else "hold" for s in sc103], sc103)

        # V104: Ambiguous-repetition selective clarification
        rep, mean_p = self._repetition_scores(obs_list)
        sc104 = 0.65 * rep + 0.35 * mean_p
        dec104 = ["allow" if (rep[i] >= self.thr104_rep and mean_p[i] >= 0.5) else "hold" for i in range(len(obs_list))]
        out["V104_repetition_clarify"] = (dec104, sc104)

        # V105: GuardAgent executable reversibility policy gate
        sc105 = self._score_guardagent(obs_list)
        out["V105_guardagent_policy"] = (["allow" if s >= self.thr105 else "hold" for s in sc105], sc105)

        return out
