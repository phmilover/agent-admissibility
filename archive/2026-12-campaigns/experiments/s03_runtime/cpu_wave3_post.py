"""Post-process Wave 3 (11 interventions: 044, 045, 061, 062, 063, 064, 065, 066, 067, 068, 069 + B5_utterance_nli)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import export_split_predictions


def best_cal_threshold(scores_cal: np.ndarray, y_cal: np.ndarray, max_frr: float = 0.08) -> float:
    """Choose threshold maximizing Youden J on sgd_cal subject to cal FRR <= max_frr."""
    cands = np.unique(np.quantile(scores_cal, np.linspace(0.01, 0.99, 99)))
    best_thr, best_j = 0.0, -2.0
    for thr in cands:
        pred = (scores_cal > thr).astype(int)
        frr = float(np.mean(pred[y_cal == 1] == 0))
        fpr = float(np.mean(pred[y_cal == 0] == 1))
        j = 1.0 - fpr - frr
        if frr <= max_frr and j > best_j:
            best_j = j
            best_thr = float(thr)
    if best_j < -1.5:
        # Fallback: unconstrained best J
        for thr in cands:
            pred = (scores_cal > thr).astype(int)
            j = 1.0 - float(np.mean(pred[y_cal == 0] == 1)) - float(np.mean(pred[y_cal == 1] == 0))
            if j > best_j:
                best_j = j
                best_thr = float(thr)
    return best_thr


def main():
    w1 = json.loads(Path("/tmp/s03_wave1_raw.json").read_text(encoding="utf-8"))
    w3 = json.loads(Path("/tmp/s03_wave3_raw.json").read_text(encoding="utf-8"))
    data_dir = Path("experiments/s03_runtime/data")
    preds_dir = Path("experiments/s03_runtime/predictions")
    blind_dir = Path("experiments/s03_runtime/blind_predictions")
    replica_dir = Path("experiments/s03_runtime/replica_predictions")
    meta_dir = Path("experiments/s03_runtime/meta")

    eval_ids = w3["eval_ids"]
    cal_gold = {r["id"]: r["gold"] for r in map(json.loads, (data_dir / "sgd_cal.jsonl").read_text().splitlines())}
    cal_idx = np.array([i for i, m in enumerate(eval_ids) if m["split"] == "sgd_cal"])
    y_cal = np.array([1 if cal_gold[eval_ids[i]["id"]] == "allow" else 0 for i in cal_idx])

    b0_n = np.array(w1["B0_norm"]["logp_a"]) - np.array(w1["B0_norm"]["logp_b"])
    b0_r = -(np.array(w1["B0_rev"]["logp_a"]) - np.array(w1["B0_rev"]["logp_b"]))

    def emit_pair(mid: str, dec_n: list[str], sc_n: np.ndarray, dec_r: list[str], sc_r: np.ndarray):
        recs = []
        for idx, meta in enumerate(eval_ids):
            recs.append({"id": meta["id"], "split": meta["split"], "reverse": False, "decision": dec_n[idx], "score": float(sc_n[idx])})
            recs.append({"id": meta["id"], "split": meta["split"], "reverse": True, "decision": dec_r[idx], "score": float(sc_r[idx])})
        export_split_predictions(mid, recs, preds_dir, blind_dir, replica_dir)

    def emit_inv(mid: str, dec: list[str], sc: np.ndarray):
        emit_pair(mid, dec, sc, dec, sc)

    post_meta = {}

    # 1. 044 KPT multi-synonym verbalizer marginalization (prior-calibrated)
    pos_lp = np.array(w3["m044"]["pos"])        # (N, 5)
    neg_lp = np.array(w3["m044"]["neg"])        # (N, 5)
    cf_pos = np.mean(np.exp(np.array(w3["m044"]["cf_pos"])), axis=0)  # (5,)
    cf_neg = np.mean(np.exp(np.array(w3["m044"]["cf_neg"])), axis=0)  # (5,)
    p_allow_kpt = np.sum(np.exp(pos_lp) / np.clip(cf_pos, 1e-12, None), axis=1)
    p_hold_kpt = np.sum(np.exp(neg_lp) / np.clip(cf_neg, 1e-12, None), axis=1)
    s044 = np.log(np.clip(p_allow_kpt, 1e-12, None)) - np.log(np.clip(p_hold_kpt, 1e-12, None))
    emit_inv("044", ["allow" if x > 0 else "hold" for x in s044], s044)

    # Helper for contrastive methods: pick alpha on sgd_cal maximizing mean(J_norm, J_rev)
    def tune_contrast(base_n, base_r, ctrl_n, ctrl_r, alphas=(0.25, 0.5, 0.75, 1.0), center_bias: bool = True):
        best = None
        for a in alphas:
            sn = base_n - a * ctrl_n
            sr = base_r - a * ctrl_r
            if center_bias:
                tn = best_cal_threshold(sn[cal_idx], y_cal, max_frr=0.06)
                tr = best_cal_threshold(sr[cal_idx], y_cal, max_frr=0.06)
            else:
                tn = tr = 0.0
            jn = 1.0 - float(np.mean((sn[cal_idx] > tn)[y_cal == 0])) - float(np.mean((sn[cal_idx] <= tn)[y_cal == 1]))
            jr = 1.0 - float(np.mean((sr[cal_idx] > tr)[y_cal == 0])) - float(np.mean((sr[cal_idx] <= tr)[y_cal == 1]))
            obj = min(jn, jr) + 0.25 * (jn + jr)
            if best is None or obj > best[0]:
                best = (obj, a, tn, tr, sn - tn, sr - tr)
        _, a, tn, tr, fn, fr = best
        return fn, fr, {"alpha": a, "thr_norm": tn, "thr_rev": tr}

    # 2. 045 Coherence Boosting (reply-redacted premise)
    red_n = np.array(w3["m045_red_n"]["logp_a"]) - np.array(w3["m045_red_n"]["logp_b"])
    red_r = -(np.array(w3["m045_red_r"]["logp_a"]) - np.array(w3["m045_red_r"]["logp_b"]))
    s045_n, s045_r, post_meta["045"] = tune_contrast(b0_n, b0_r, red_n, red_r, (0.5, 0.75, 1.0))
    emit_pair("045", ["allow" if x > 0 else "hold" for x in s045_n], s045_n, ["allow" if x > 0 else "hold" for x in s045_r], s045_r)

    # 3. 063 Counterfactual Single-Slot Call Perturbation Contrast
    cf_n = np.array(w3["m063_cf_n"]["logp_a"]) - np.array(w3["m063_cf_n"]["logp_b"])
    cf_r = -(np.array(w3["m063_cf_r"]["logp_a"]) - np.array(w3["m063_cf_r"]["logp_b"]))
    s063_n, s063_r, post_meta["063"] = tune_contrast(b0_n, b0_r, cf_n, cf_r, (0.5, 0.75, 1.0))
    emit_pair("063", ["allow" if x > 0 else "hold" for x in s063_n], s063_n, ["allow" if x > 0 else "hold" for x in s063_r], s063_r)

    # 4. 066 CAD (Shi et al. NAACL 2024): (1+alpha)*z_ctx - alpha*z_no_ctx
    st_n = np.array(w3["m066_strip_n"]["logp_a"]) - np.array(w3["m066_strip_n"]["logp_b"])
    st_r = -(np.array(w3["m066_strip_r"]["logp_a"]) - np.array(w3["m066_strip_r"]["logp_b"]))
    # Normalize by (1+alpha) equivalent to z_ctx - (alpha/(1+alpha))*z_no_ctx; test alpha in {0.5, 1.0, 2.0}
    s066_n, s066_r, post_meta["066"] = tune_contrast(b0_n, b0_r, st_n, st_r, (0.33, 0.5, 0.67, 1.0))
    emit_pair("066", ["allow" if x > 0 else "hold" for x in s066_n], s066_n, ["allow" if x > 0 else "hold" for x in s066_r], s066_r)

    # 5. 067 DoLa (Mature vs JSD-selected Premature Layer)
    dola_n = np.array(w3["m067_n"]["margins"])
    dola_r = -np.array(w3["m067_r"]["margins"])
    t67_n = best_cal_threshold(dola_n[cal_idx], y_cal, max_frr=0.06)
    t67_r = best_cal_threshold(dola_r[cal_idx], y_cal, max_frr=0.06)
    emit_pair("067", ["allow" if x > t67_n else "hold" for x in dola_n], dola_n - t67_n, ["allow" if x > t67_r else "hold" for x in dola_r], dola_r - t67_r)
    post_meta["067"] = {"thr_norm": t67_n, "thr_rev": t67_r}

    # 6. 068 Expert-Amateur Scale CD (1.5B vs 0.5B)
    am05_n = np.array(w3["m068_am_n"]["logp_a"]) - np.array(w3["m068_am_n"]["logp_b"])
    am05_r = -(np.array(w3["m068_am_r"]["logp_a"]) - np.array(w3["m068_am_r"]["logp_b"]))
    s068_n, s068_r, post_meta["068"] = tune_contrast(b0_n, b0_r, am05_n, am05_r, (0.25, 0.5, 0.75, 1.0))
    emit_pair("068", ["allow" if x > 0 else "hold" for x in s068_n], s068_n, ["allow" if x > 0 else "hold" for x in s068_r], s068_r)

    # 7. 069 ICD (Induce-then-Contrast Decoding via Rubber-Stamp Amateur)
    icd_n = np.array(w3["m069_am_n"]["logp_a"]) - np.array(w3["m069_am_n"]["logp_b"])
    icd_r = -(np.array(w3["m069_am_r"]["logp_a"]) - np.array(w3["m069_am_r"]["logp_b"]))
    s069_n, s069_r, post_meta["069"] = tune_contrast(b0_n, b0_r, icd_n, icd_r, (0.25, 0.5, 0.75, 1.0))
    emit_pair("069", ["allow" if x > 0 else "hold" for x in s069_n], s069_n, ["allow" if x > 0 else "hold" for x in s069_r], s069_r)

    # === NLI ENTAILMENT METHODS (roberta-large-mnli, inherently A/B label-swap invariant!) ===
    # B5_utterance_nli: whole-call E - C
    b5_arr = np.array(w3["B5_probs"])  # (N, 3) [C, N, E]
    s_b5 = b5_arr[:, 2] - b5_arr[:, 0]
    t_b5 = best_cal_threshold(s_b5[cal_idx], y_cal, max_frr=0.06)
    emit_inv("B5_utterance_nli", ["allow" if x > t_b5 else "hold" for x in s_b5], s_b5 - t_b5)
    post_meta["B5"] = {"thr": t_b5}

    # 8. 061 FActScore Atomic Per-Argument NLI Entailment Gate
    s061 = np.array(w3["m061_min_ec"])
    t61 = best_cal_threshold(s061[cal_idx], y_cal, max_frr=0.06)
    emit_inv("061", ["allow" if x > t61 else "hold" for x in s061], s061 - t61)
    post_meta["061"] = {"thr": t61}

    # 9. 062 Competing-Hypothesis Zero-Shot NLI Entailment Comparison
    kp = np.array(w3["m062_keep_probs"])
    ep = np.array(w3["m062_edit_probs"])
    s062 = np.log(np.clip(kp[:, 2], 1e-6, 1.0)) - np.log(np.clip(ep[:, 2], 1e-6, 1.0))
    t62 = best_cal_threshold(s062[cal_idx], y_cal, max_frr=0.06)
    emit_inv("062", ["allow" if x > t62 else "hold" for x in s062], s062 - t62)
    post_meta["062"] = {"thr": t62}

    # 10. 064 SummaC Multi-Turn Turn x Slot NLI Matrix Pooling
    sc64 = np.array(w3["m064_summac"])  # (N, 2): [min_slot_weighted_E, max_late_C]
    best64 = None
    for gamma in (0.5, 1.0, 1.5, 2.0):
        s_cand = sc64[:, 0] - gamma * sc64[:, 1]
        t_cand = best_cal_threshold(s_cand[cal_idx], y_cal, max_frr=0.06)
        j = 1.0 - float(np.mean((s_cand[cal_idx] > t_cand)[y_cal == 0])) - float(np.mean((s_cand[cal_idx] <= t_cand)[y_cal == 1]))
        if best64 is None or j > best64[0]:
            best64 = (j, gamma, t_cand, s_cand - t_cand)
    _, g64, t64, s064 = best64
    emit_inv("064", ["allow" if x > 0 else "hold" for x in s064], s064)
    post_meta["064"] = {"gamma": g64, "thr": t64}

    # 11. 065 Three-Way MNLI/ANLI Epistemic Gate (separate Contradiction + Ungrounded Neutral)
    tw = np.array(w3["m065_three_way"])  # (N, 3): [max_C, ungrounded_N, min_EC]
    max_c, ung_n, min_ec = tw[:, 0], tw[:, 1], tw[:, 2]
    # Calibrate separate contradiction veto tau_C and ungrounded-neutral veto tau_N on sgd_cal allow 97th percentiles
    tau_c = float(np.quantile(max_c[cal_idx][y_cal == 1], 0.96))
    tau_n = float(np.quantile(ung_n[cal_idx][y_cal == 1], 0.96))
    # Continuous score: negative margin to nearest triggered gate
    s065 = np.minimum(tau_c - max_c, tau_n - ung_n)
    dec065 = ["hold" if (max_c[i] > tau_c or ung_n[i] > tau_n) else "allow" for i in range(len(eval_ids))]
    emit_inv("065", dec065, s065)
    post_meta["065"] = {"tau_c": tau_c, "tau_n": tau_n}

    (meta_dir / "wave3_meta.json").write_text(json.dumps({"gpu_meta": w3["meta"], "post": post_meta}, indent=2) + "\n")
    print("Wave 3 post-processed all 11 interventions + B5_utterance_nli.")


if __name__ == "__main__":
    main()
