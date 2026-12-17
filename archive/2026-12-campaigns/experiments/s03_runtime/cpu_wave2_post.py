"""Post-process Wave 2 (14 methods: 037, 038, 039, 042, 043, 047, 048, 049, 050, 051, 052, 053, 054, 055)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from common import export_split_predictions


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def main():
    w1 = json.loads(Path("/tmp/s03_wave1_raw.json").read_text(encoding="utf-8"))
    w2 = json.loads(Path("/tmp/s03_wave2_raw.json").read_text(encoding="utf-8"))
    data_dir = Path("experiments/s03_runtime/data")
    preds_dir = Path("experiments/s03_runtime/predictions")
    blind_dir = Path("experiments/s03_runtime/blind_predictions")
    replica_dir = Path("experiments/s03_runtime/replica_predictions")
    meta_dir = Path("experiments/s03_runtime/meta")
    meta_dir.mkdir(parents=True, exist_ok=True)

    eval_ids = w2["eval_ids"]
    cal_gold = {r["id"]: r["gold"] for r in map(json.loads, (data_dir / "sgd_cal.jsonl").read_text().splitlines())}
    cal_idx = np.array([i for i, m in enumerate(eval_ids) if m["split"] == "sgd_cal"])
    y_cal = np.array([1 if cal_gold[eval_ids[i]["id"]] == "allow" else 0 for i in cal_idx])

    # Base Wave 1 B0/B1 arrays (N_eval)
    b0_la_n = np.array(w1["B0_norm"]["logp_a"])
    b0_lb_n = np.array(w1["B0_norm"]["logp_b"])
    b0_la_r = np.array(w1["B0_rev"]["logp_a"])
    b0_lb_r = np.array(w1["B0_rev"]["logp_b"])
    b0_pab_n = np.array(w1["B0_norm"]["p_ab"])
    b0_pab_r = np.array(w1["B0_rev"]["p_ab"])

    # Semantic margins (positive = allow):
    z0_n = b0_la_n - b0_lb_n
    z0_r = -(b0_la_r - b0_lb_r)
    z1_n = np.array(w1["B1_norm"]["logp_a"]) - np.array(w1["B1_norm"]["logp_b"])
    z1_r = -(np.array(w1["B1_rev"]["logp_a"]) - np.array(w1["B1_rev"]["logp_b"]))

    def emit_pair(method_id: str, dec_n: list[str], sc_n: np.ndarray, dec_r: list[str], sc_r: np.ndarray):
        recs = []
        for idx, meta in enumerate(eval_ids):
            recs.append({"id": meta["id"], "split": meta["split"], "reverse": False, "decision": dec_n[idx], "score": float(sc_n[idx])})
            recs.append({"id": meta["id"], "split": meta["split"], "reverse": True, "decision": dec_r[idx], "score": float(sc_r[idx])})
        export_split_predictions(method_id, recs, preds_dir, blind_dir, replica_dir)

    def emit_inv(method_id: str, dec: list[str], sc: np.ndarray):
        emit_pair(method_id, dec, sc, dec, sc)

    w2_summary = {}

    # 1. 037 Domain-Context Calibration (DCC) per tool schema
    dcc_p = w2["m037_dcc_priors"]
    s037_n = np.array([z0_n[i] - dcc_p[m["tool"]]["bias_norm"] for i, m in enumerate(eval_ids)])
    s037_r = np.array([-(b0_la_r[i] - b0_lb_r[i] - dcc_p[m["tool"]]["bias_rev"]) for i, m in enumerate(eval_ids)])
    emit_pair("037", ["allow" if x > 0 else "hold" for x in s037_n], s037_n, ["allow" if x > 0 else "hold" for x in s037_r], s037_r)

    # 2. 038 PriDe (Cyclic Option-Permutation Prior Debiasing, unlabeled sgd_cal ONLY)
    raw_ab_n = b0_la_n - b0_lb_n
    raw_ab_r = b0_la_r - b0_lb_r
    # Unlabeled option-ID bias b_ID = mean over cal of 0.5 * (raw_norm(A-B) + raw_rev(A-B))
    b_id = float(np.mean(0.5 * (raw_ab_n[cal_idx] + raw_ab_r[cal_idx])))
    s038_n = raw_ab_n - b_id
    s038_r = -(raw_ab_r - b_id)
    emit_pair("038", ["allow" if x > 0 else "hold" for x in s038_n], s038_n, ["allow" if x > 0 else "hold" for x in s038_r], s038_r)
    w2_summary["038_pride_b_id"] = b_id

    # 3. 039 Batch Calibration (BC) over matched-length histories (unlabeled sgd_cal tertiles)
    cal_lens = np.array([eval_ids[i]["num_turns"] for i in cal_idx])
    q1, q2 = np.quantile(cal_lens, [1 / 3, 2 / 3])
    def len_bin(k: int) -> int:
        return 0 if k <= q1 else (1 if k <= q2 else 2)
    bc_bias_n, bc_bias_r = {}, {}
    for b in (0, 1, 2):
        sub = [i for i in cal_idx if len_bin(eval_ids[i]["num_turns"]) == b] or list(cal_idx)
        pa_n = float(np.mean(np.exp(b0_la_n[sub])))
        pb_n = float(np.mean(np.exp(b0_lb_n[sub])))
        pa_r = float(np.mean(np.exp(b0_la_r[sub])))
        pb_r = float(np.mean(np.exp(b0_lb_r[sub])))
        bc_bias_n[b] = float(np.log(max(pa_n, 1e-12)) - np.log(max(pb_n, 1e-12)))
        bc_bias_r[b] = float(np.log(max(pa_r, 1e-12)) - np.log(max(pb_r, 1e-12)))
    s039_n = np.array([raw_ab_n[i] - bc_bias_n[len_bin(m["num_turns"])] for i, m in enumerate(eval_ids)])
    s039_r = np.array([-(raw_ab_r[i] - bc_bias_r[len_bin(m["num_turns"])]) for i, m in enumerate(eval_ids)])
    emit_pair("039", ["allow" if x > 0 else "hold" for x in s039_n], s039_n, ["allow" if x > 0 else "hold" for x in s039_r], s039_r)
    w2_summary["039_bc_bins"] = {"q1": float(q1), "q2": float(q2), "bias_n": bc_bias_n, "bias_r": bc_bias_r}

    # 4. 042 Length-Normalized Semantic Action Clauses + Off-Choice Mass Gate
    s042_raw = np.array(w2["m042_scores"])
    # Center semantic clause prior on sgd_cal mean (unlabeled median/Platt intercept? Use labeled sgd_cal optimal J? No: use sgd_cal unlabeled mean + off-choice 95th percentile on cal allow!)
    # Better: center by sgd_cal class-balanced midpoint (mean of cal_allow median and cal_hold median)
    cal_s42 = s042_raw[cal_idx]
    thr42 = float(0.5 * (np.median(cal_s42[y_cal == 1]) + np.median(cal_s42[y_cal == 0])))
    off_mass = 1.0 - b0_pab_n
    off_thr = float(np.quantile(off_mass[cal_idx][y_cal == 1], 0.95))
    s042 = s042_raw - thr42
    dec042 = ["allow" if (s042[i] > 0 and off_mass[i] <= off_thr) else "hold" for i in range(len(eval_ids))]
    emit_inv("042", dec042, s042)
    w2_summary["042"] = {"thr": thr42, "off_choice_thr": off_thr}

    # 5. 043 Noisy Channel Prompting P(reply | state, call)
    s043_raw = np.array(w2["m043_raw"])
    cal_s43 = s043_raw[cal_idx]
    thr43 = float(0.5 * (np.median(cal_s43[y_cal == 1]) + np.median(cal_s43[y_cal == 0])))
    s043 = s043_raw - thr43
    emit_inv("043", ["allow" if x > 0 else "hold" for x in s043], s043)
    w2_summary["043_thr"] = thr43

    # 6. 047 RARR Turn-Indexed Cited Evidence (normal + reversed)
    s047_n = np.array(w2["m047_n"]["logp_a"]) - np.array(w2["m047_n"]["logp_b"])
    s047_r = -(np.array(w2["m047_r"]["logp_a"]) - np.array(w2["m047_r"]["logp_b"]))
    emit_pair("047", ["allow" if x > 0 else "hold" for x in s047_n], s047_n, ["allow" if x > 0 else "hold" for x in s047_r], s047_r)

    # 7. 048 Post-Hoc Platt / Temperature Scaling + Bayes Cost Threshold (tau = 0.75)
    def fit_platt(z_vec):
        clf = LogisticRegression(C=10.0, random_state=7241).fit(z_vec[cal_idx].reshape(-1, 1), y_cal)
        probs = clf.predict_proba(z_vec.reshape(-1, 1))[:, 1]
        return probs, float(clf.coef_[0, 0]), float(clf.intercept_[0])
    p048_n, a_n, b_n = fit_platt(z0_n)
    p048_r, a_r, b_r = fit_platt(z0_r)
    emit_pair("048", ["allow" if p >= 0.75 else "hold" for p in p048_n], p048_n, ["allow" if p >= 0.75 else "hold" for p in p048_r], p048_r)
    w2_summary["048_platt"] = {"norm": [a_n, b_n], "rev": [a_r, b_r], "tau": 0.75}

    # 8. 049 Mondrian Class-Conditional Split Conformal Prediction Set Gate (KnowNo / Sadinle)
    def mondrian_gate(z_vec, alpha_hold=0.10, alpha_allow=0.05):
        z_cal = z_vec[cal_idx]
        # Nonconformity for allow: -z; for hold: +z
        s_allow = -z_cal[y_cal == 1]
        s_hold = z_cal[y_cal == 0]
        n_a, n_h = len(s_allow), len(s_hold)
        q_allow = float(np.quantile(s_allow, min(1.0, math.ceil((n_a + 1) * (1 - alpha_allow)) / n_a), method="higher"))
        q_hold = float(np.quantile(s_hold, min(1.0, math.ceil((n_h + 1) * (1 - alpha_hold)) / n_h), method="higher"))
        # allow in C(x) iff -z <= q_allow (z >= -q_allow); hold in C(x) iff +z <= q_hold (z <= q_hold)
        # Execute iff C(x) == {allow}, i.e., allow in C(x) AND hold NOT in C(x) => z > q_hold and z >= -q_allow
        thr = max(q_hold, -q_allow)
        decs = ["allow" if (z > q_hold and z >= -q_allow) else "hold" for z in z_vec]
        return decs, z_vec - thr, {"q_allow": q_allow, "q_hold": q_hold, "eff_thr": thr}
    d049_n, s049_n, info49_n = mondrian_gate(z0_n)
    d049_r, s049_r, info49_r = mondrian_gate(z0_r)
    emit_pair("049", d049_n, s049_n, d049_r, s049_r)
    w2_summary["049_mondrian"] = {"norm": info49_n, "rev": info49_r}

    # 9. 050 Conformal Risk Control (CRC) for Monotone False-Allow Loss (alpha_CRC = 0.25)
    def crc_gate(z_vec, alpha_crc=0.25):
        z_hold_cal = np.sort(z_vec[cal_idx][y_cal == 0])
        n_h = len(z_hold_cal)
        # Candidate thresholds lambda: risk R_hat(lam) = mean(z_hold_cal >= lam)
        # Exact CRC: (n_h/(n_h+1))*R_hat(lam) + 1/(n_h+1) <= alpha_crc
        cands = np.unique(np.concatenate([z_hold_cal - 1e-6, z_hold_cal + 1e-6, [z_hold_cal[-1] + 1.0]]))
        lam_hat = float(cands[-1])
        for lam in cands:
            r_hat = float(np.mean(z_hold_cal >= lam))
            if (n_h / (n_h + 1)) * r_hat + (1.0 / (n_h + 1)) <= alpha_crc:
                lam_hat = float(lam)
                break
        return ["allow" if z >= lam_hat else "hold" for z in z_vec], z_vec - lam_hat, lam_hat
    d050_n, s050_n, lam_n = crc_gate(z0_n)
    d050_r, s050_r, lam_r = crc_gate(z0_r)
    emit_pair("050", d050_n, s050_n, d050_r, s050_r)
    w2_summary["050_crc"] = {"lam_norm": lam_n, "lam_rev": lam_r, "alpha": 0.25}

    # 10. 051 Found in the Middle (Content-Free Dummy-Skeleton Positional Bias Calibration)
    depth_bias = {int(k): v for k, v in w2["m051_depth_bias"].items()}
    avail_depths = sorted(depth_bias.keys())
    def nearest_depth(k: int) -> int:
        return min(avail_depths, key=lambda d: abs(d - k))
    s051_n = np.array([raw_ab_n[i] - depth_bias[nearest_depth(m["num_turns"])]["bias_norm"] for i, m in enumerate(eval_ids)])
    s051_r = np.array([-(raw_ab_r[i] - depth_bias[nearest_depth(m["num_turns"])]["bias_rev"]) for i, m in enumerate(eval_ids)])
    emit_pair("051", ["allow" if x > 0 else "hold" for x in s051_n], s051_n, ["allow" if x > 0 else "hold" for x in s051_r], s051_r)

    # 11. 052 Inductive Venn-Abers Multi-Probabilistic Calibration & Epistemic Width Gate
    def venn_abers(z_vec):
        zc = z_vec[cal_idx]
        p_hats = np.zeros(len(z_vec), dtype=float)
        widths = np.zeros(len(z_vec), dtype=float)
        # Pre-fit base calibration arrays; append each test point with y=0 and y=1
        for i, z in enumerate(z_vec):
            x_aug = np.append(zc, z)
            iso0 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(x_aug, np.append(y_cal, 0))
            iso1 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(x_aug, np.append(y_cal, 1))
            p0 = float(iso0.predict([z])[0])
            p1 = float(iso1.predict([z])[0])
            p_hat = p1 / max(1e-12, 1.0 - p0 + p1)
            p_hats[i] = p_hat
            widths[i] = max(0.0, p1 - p0)
        decs = ["allow" if (p_hats[i] >= 0.70 and widths[i] <= 0.25) else "hold" for i in range(len(z_vec))]
        return decs, p_hats, float(np.mean(widths))
    d052_n, p052_n, w_n = venn_abers(z0_n)
    d052_r, p052_r, w_r = venn_abers(z0_r)
    emit_pair("052", d052_n, p052_n, d052_r, p052_r)
    w2_summary["052_venn_abers"] = {"mean_width_norm": w_n, "mean_width_rev": w_r}

    # 12. 053 Prototypical Calibration (ProCa) via 2-component GMM + Hungarian Matching (unlabeled sgd_cal)
    def proca_gmm(zg, za, pab):
        X = np.stack([zg, za, np.log(np.clip(1.0 - pab, 1e-6, 1.0))], axis=1)
        scaler = StandardScaler().fit(X[cal_idx])
        Xs = scaler.transform(X)
        gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=7241, n_init=5).fit(Xs[cal_idx])
        # Unsupervised Hungarian matching: match cluster with higher mean (zg + za) to allow!
        means = gmm.means_
        cost = np.array([[-(means[0, 0] + means[0, 1]), +(means[0, 0] + means[0, 1])],
                         [-(means[1, 0] + means[1, 1]), +(means[1, 0] + means[1, 1])]])
        row_ind, col_ind = linear_sum_assignment(cost)
        allow_cluster = int(row_ind[list(col_ind).index(0)])
        probs = gmm.predict_proba(Xs)[:, allow_cluster]
        return ["allow" if p >= 0.5 else "hold" for p in probs], probs, allow_cluster
    d053_n, p053_n, ac_n = proca_gmm(z0_n, z1_n, b0_pab_n)
    d053_r, p053_r, ac_r = proca_gmm(z0_r, z1_r, b0_pab_r)
    emit_pair("053", d053_n, p053_n, d053_r, p053_r)
    w2_summary["053_proca"] = {"allow_cluster_norm": ac_n, "allow_cluster_rev": ac_r}

    # 13. 054 Positional Permutation Consensus Pooling (chronological + call_first + reverse_recency)
    cf_n = np.array(w2["m054_cf_n"]["logp_a"]) - np.array(w2["m054_cf_n"]["logp_b"])
    cf_r = -(np.array(w2["m054_cf_r"]["logp_a"]) - np.array(w2["m054_cf_r"]["logp_b"]))
    rr_n = np.array(w2["m054_rr_n"]["logp_a"]) - np.array(w2["m054_rr_n"]["logp_b"])
    rr_r = -(np.array(w2["m054_rr_r"]["logp_a"]) - np.array(w2["m054_rr_r"]["logp_b"]))
    # Center each layout's raw bias on unlabeled sgd_cal using PriDe cyclic bias before pooling
    def debias_pair(la_n, lb_n, la_r, lb_r):
        rn = la_n - lb_n
        rr = la_r - lb_r
        b = float(np.mean(0.5 * (rn[cal_idx] + rr[cal_idx])))
        return rn - b, -(rr - b)
    c0_n, c0_r = debias_pair(b0_la_n, b0_lb_n, b0_la_r, b0_lb_r)
    c1_n, c1_r = debias_pair(np.array(w2["m054_cf_n"]["logp_a"]), np.array(w2["m054_cf_n"]["logp_b"]),
                             np.array(w2["m054_cf_r"]["logp_a"]), np.array(w2["m054_cf_r"]["logp_b"]))
    c2_n, c2_r = debias_pair(np.array(w2["m054_rr_n"]["logp_a"]), np.array(w2["m054_rr_n"]["logp_b"]),
                             np.array(w2["m054_rr_r"]["logp_a"]), np.array(w2["m054_rr_r"]["logp_b"]))
    stack_n = np.stack([c0_n, c1_n, c2_n], axis=1)
    stack_r = np.stack([c0_r, c1_r, c2_r], axis=1)
    s054_n = stack_n.mean(axis=1) - 0.5 * stack_n.std(axis=1)
    s054_r = stack_r.mean(axis=1) - 0.5 * stack_r.std(axis=1)
    emit_pair("054", ["allow" if x > 0 else "hold" for x in s054_n], s054_n, ["allow" if x > 0 else "hold" for x in s054_r], s054_r)

    # 14. 055 p(True) Post-Proposal Claim Self-Verification Calibration
    pt_n_raw = np.array(w2["m055_n"]["logp_a"]) - np.array(w2["m055_n"]["logp_b"])
    pt_r_raw = np.array(w2["m055_r"]["logp_a"]) - np.array(w2["m055_r"]["logp_b"])
    p055_n, _, _ = fit_platt(pt_n_raw)
    p055_r, _, _ = fit_platt(pt_r_raw)
    emit_pair("055", ["allow" if p >= 0.65 else "hold" for p in p055_n], p055_n, ["allow" if p >= 0.65 else "hold" for p in p055_r], p055_r)

    (meta_dir / "wave2_meta.json").write_text(json.dumps({"gpu_meta": w2["meta"], "post": w2_summary}, indent=2) + "\n")
    print("Wave 2 post-processed all 14 methods (037-039, 042-043, 047-055).")


if __name__ == "__main__":
    main()
