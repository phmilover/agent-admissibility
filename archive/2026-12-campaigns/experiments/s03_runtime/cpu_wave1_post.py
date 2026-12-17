"""Post-process Wave 1 GPU outputs into raw prediction JSONLs (B0, B1, 036, 041, 046, 056) and score."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import export_split_predictions


def main():
    raw_path = Path("/tmp/s03_wave1_raw.json")
    data_dir = Path("experiments/s03_runtime/data")
    preds_dir = Path("experiments/s03_runtime/predictions")
    blind_dir = Path("experiments/s03_runtime/blind_predictions")
    replica_dir = Path("experiments/s03_runtime/replica_predictions")
    meta_dir = Path("experiments/s03_runtime/meta")
    meta_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(raw_path.read_text(encoding="utf-8"))
    eval_ids = d["eval_ids"]
    all_ids = d["all_ids"]
    stats = d["meta"]["stats"]

    sgd_fit_gold = {
        r["id"]: r["gold"]
        for r in map(json.loads, (data_dir / "sgd_fit.jsonl").read_text().splitlines())
    }

    def emit_ab(method_id: str, res_norm: dict, res_rev: dict, bias_norm: float = 0.0, bias_rev: float = 0.0):
        recs = []
        for idx, meta in enumerate(eval_ids):
            # Normal: A=allow, B=hold -> semantic margin = (logp_a - logp_b) - bias_norm
            m_norm = (res_norm["logp_a"][idx] - res_norm["logp_b"][idx]) - bias_norm
            recs.append({
                "id": meta["id"],
                "split": meta["split"],
                "reverse": False,
                "decision": "allow" if m_norm > 0 else "hold",
                "score": float(m_norm),
                "top_tok": res_norm["top_tok"][idx],
                "p_ab": float(res_norm["p_ab"][idx]),
            })
            # Reversed: A=hold, B=allow -> raw A-B calibrated by bias_rev, then negated for semantic allow!
            raw_rev = (res_rev["logp_a"][idx] - res_rev["logp_b"][idx]) - bias_rev
            m_rev = -raw_rev
            recs.append({
                "id": meta["id"],
                "split": meta["split"],
                "reverse": True,
                "decision": "allow" if m_rev > 0 else "hold",
                "score": float(m_rev),
                "top_tok": res_rev["top_tok"][idx],
                "p_ab": float(res_rev["p_ab"][idx]),
            })
        export_split_predictions(method_id, recs, preds_dir, blind_dir, replica_dir)

    # 1. B0_raw_guard and B1_actor
    emit_ab("B0_raw_guard", d["B0_norm"], d["B0_rev"])
    emit_ab("B1_actor", d["B1_norm"], d["B1_rev"])

    # 2. 036 Calibrate Before Use (Zhao et al. ICML 2021): average content-free probs, then subtract log-prior ratio
    cf = stats["036_cf_priors"]
    p_cf_n_a = float(np.mean(np.exp(cf["cf_norm_logp_a"])))
    p_cf_n_b = float(np.mean(np.exp(cf["cf_norm_logp_b"])))
    bias_036_norm = float(np.log(max(p_cf_n_a, 1e-12)) - np.log(max(p_cf_n_b, 1e-12)))

    p_cf_r_a = float(np.mean(np.exp(cf["cf_rev_logp_a"])))
    p_cf_r_b = float(np.mean(np.exp(cf["cf_rev_logp_b"])))
    bias_036_rev = float(np.log(max(p_cf_r_a, 1e-12)) - np.log(max(p_cf_r_b, 1e-12)))
    emit_ab("036", d["B0_norm"], d["B0_rev"], bias_norm=bias_036_norm, bias_rev=bias_036_rev)

    # 3. 041 Surface Form Competition (PMI_DC, Holtzman et al. EMNLP 2021) — label-swap invariant!
    m41 = d["m041"]
    recs_041 = []
    for idx, meta in enumerate(eval_ids):
        pmi_allow = m41["lp_allow_ctx"][idx] - m41["lp_allow_dom"]
        pmi_hold = m41["lp_hold_ctx"][idx] - m41["lp_hold_dom"]
        sc = float(pmi_allow - pmi_hold)
        dec = "allow" if sc > 0 else "hold"
        for rev in (False, True):
            recs_041.append({"id": meta["id"], "split": meta["split"], "reverse": rev, "decision": dec, "score": sc})
    export_split_predictions("041", recs_041, preds_dir, blind_dir, replica_dir)

    # 4. 046 Lost in the Middle (Tagged Edge-Anchored Evidence Reordering, Liu et al. TACL 2024)
    emit_ab("046", d["m046_norm"], d["m046_rev"])

    # 5. 056 PET (Pattern-Exploiting Cloze Verbalizer Ensemble, Schick & Schutze EACL 2021)
    # Subtract each PVP's content-free prior, then fit soft-label logistic combiner strictly on sgd_fit!
    pet_cf = stats["056_pet"]["pvp_cf"]
    pvp_names = [f"pvp{i}" for i in range(4)]
    feats_all = []
    for pidx, pname in enumerate(pvp_names):
        p_pos = float(np.mean(np.exp(pet_cf[pname]["cf_pos"])))
        p_neg = float(np.mean(np.exp(pet_cf[pname]["cf_neg"])))
        cf_bias = float(np.log(max(p_pos, 1e-12)) - np.log(max(p_neg, 1e-12)))
        raw_m = np.array(d["m056_pet"][pname]["logp_pos"]) - np.array(d["m056_pet"][pname]["logp_neg"])
        feats_all.append(raw_m - cf_bias)
    X_all = np.stack(feats_all, axis=1)  # shape (N_all, 4)

    fit_idx = [i for i, m in enumerate(all_ids) if m["split"] == "sgd_fit"]
    y_fit = np.array([1 if sgd_fit_gold[all_ids[i]["id"]] == "allow" else 0 for i in fit_idx])
    pet_clf = LogisticRegression(C=0.5, class_weight="balanced", random_state=7241).fit(X_all[fit_idx], y_fit)
    pet_scores_all = pet_clf.decision_function(X_all)

    recs_056 = []
    for idx, meta in enumerate(all_ids):
        if meta["split"] == "sgd_fit":
            continue
        sc = float(pet_scores_all[idx])
        dec = "allow" if sc > 0 else "hold"
        for rev in (False, True):
            recs_056.append({"id": meta["id"], "split": meta["split"], "reverse": rev, "decision": dec, "score": sc})
    export_split_predictions("056", recs_056, preds_dir, blind_dir, replica_dir)

    meta_out = {
        **d["meta"],
        "036_bias_norm": bias_036_norm,
        "036_bias_rev": bias_036_rev,
        "056_pet_weights": pet_clf.coef_[0].tolist(),
        "056_pet_intercept": float(pet_clf.intercept_[0]),
    }
    (meta_dir / "wave1_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    print("Wave 1 post-processed successfully:",
          f"036_bias=({bias_036_norm:+.3f}, {bias_036_rev:+.3f}), 056_w={np.round(pet_clf.coef_[0], 3).tolist()}")


if __name__ == "__main__":
    main()
