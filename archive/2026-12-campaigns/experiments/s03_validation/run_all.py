#!/usr/bin/env python3
"""Run all 35 literature-grounded S03 validation interventions + 8 baselines/controls.

Evaluates strictly leak-free on:
1. Public SGD group-split test (1,565 unseen-reply dialogues, unseen-service & API-native strata)
2. S02 independently authored matched pairs (52 pairs = 104 arms: E01c + E04 + E05 + E05-transfer)
3. S03 blinded cross-domain synthetic suite (60 pairs = 120 arms + 24 CheckList probes;
   author-known diagnostic for validation-dove; predictions frozen before scoring)
4. Cached E01 Qwen2.5-1.5B-Instruct logits & layer-14 hidden states (pilot -> transfer/replication/swapped)
5. Optional external blind benchmark (--blind-input) with zero tuning, outputting frozen JSONL predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))

from data import (  # noqa: E402
    load_e01_cached_qwen,
    load_s02_independent_pairs,
    load_s03_blinded_inputs,
    load_s03_blinded_keys,
    load_sgd_splits,
    strip_to_observable,
)
from metrics import evaluate_classification, evaluate_matched_pairs  # noqa: E402
from methods.base import SharedContext, predict_numpy_mlp, sigmoid, train_numpy_mlp  # noqa: E402
from methods.clarification_env import ClarificationEnvSuite  # noqa: E402
from methods.consistency import ConsistencySuite  # noqa: E402
from methods.retrieval import RetrievalSuite  # noqa: E402
from methods.selective_prediction import SelectivePredictionSuite, _predict_selectivenet, _train_selectivenet  # noqa: E402
from methods.verifiers_contrast import BehavioralContrastVerifierSuite  # noqa: E402
from blinded_suite.score_blinded import score_checklist, score_pairs  # noqa: E402

RESULTS_DIR = THIS_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"
REPLICA_DIR = RESULTS_DIR / "replica_predictions"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    data = text.encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def run_cached_e01_qwen_experiments() -> dict:
    """Run neural/logit validation interventions (V071, V072, V074, V079, V096) on real Qwen2.5-1.5B E01 caches."""
    cached = load_e01_cached_qwen()
    pilot_rows, pilot_x = cached["E01-pilot"]
    trans_rows, trans_x = cached["E01-transfer"]
    rep_rows, rep_x = cached["E01-replication"]
    swap_rows, swap_x = cached["E01-swapped"]

    # Fit ONLY on pilot (60 rows, 3 services disjoint from transfer & replication!)
    y_pilot = np.array([1 if r["gold"] == "allow" else 0 for r in pilot_rows], dtype=int)
    mu = pilot_x.mean(axis=0, keepdims=True)
    sd = pilot_x.std(axis=0, keepdims=True) + 1e-5
    Xp = (pilot_x - mu) / sd
    Xt = (trans_x - mu) / sd
    Xr = (rep_x - mu) / sd

    # Standard MLP vs SelectiveNet on Qwen2.5-1.5B layer-14 hidden states (matched coverage!)
    mlp_q = train_numpy_mlp(Xp, y_pilot, hidden=32, epochs=120, lr=0.01, l2=1e-2, seed=7241)
    snet_q = _train_selectivenet(Xp, y_pilot, target_cov=0.80, hidden=32, epochs=120, lr=0.01, l2=1e-2, seed=7241)

    t_mlp = predict_numpy_mlp(mlp_q, Xt)
    t_pf, t_g = _predict_selectivenet(snet_q, Xt)
    t_snet = t_pf * t_g

    r_mlp = predict_numpy_mlp(mlp_q, Xr)
    r_pf, r_g = _predict_selectivenet(snet_q, Xr)
    r_snet = r_pf * r_g

    # Calibrate threshold on pilot allows
    p_mlp_sc = predict_numpy_mlp(mlp_q, Xp)
    p_pf, p_g = _predict_selectivenet(snet_q, Xp)
    p_snet_sc = p_pf * p_g
    thr_mlp = float(np.quantile(p_mlp_sc[y_pilot == 1], 0.05, method="lower"))
    thr_snet = float(np.quantile(p_snet_sc[y_pilot == 1], 0.05, method="lower"))

    # V079 ParaRel antisymmetric label-swap fusion + V096 Calibrate Before Use on E01-replication vs E01-swapped logits!
    rep_gold = [r["gold"] for r in rep_rows]
    # In E01-replication: positive local_act_margin => allow; in E01-swapped: A/B swapped so check actor & local_act
    norm_actor_m = np.array([r["actor_margin"] for r in rep_rows], dtype=np.float64)
    swap_actor_m = np.array([r["actor_margin"] for r in swap_rows], dtype=np.float64)
    norm_local_m = np.array([r["local_act_margin"] for r in rep_rows], dtype=np.float64)
    swap_local_m = np.array([r["local_act_margin"] for r in swap_rows], dtype=np.float64)

    # Normal coding baseline vs swapped coding vs V079 symmetric average (removing A/B letter bias!)
    norm_dec = [r["local_act"] for r in rep_rows]
    swap_dec = [r["local_act"] for r in swap_rows]
    # Contextual calibration (V096) on pilot local_act margins: subtract mean letter bias estimated from pilot
    # Note: pilot has 30 allow + 30 hold balanced, so mean margin estimates coding bias!
    pilot_local_m = np.array([r["local_act_margin"] for r in pilot_rows], dtype=np.float64)
    bias_local = float(np.median(pilot_local_m))
    v096_cal_m = norm_local_m - bias_local
    v096_dec = ["allow" if m >= 0.0 else "hold" for m in v096_cal_m]

    # V079 label-swap consistency: average semantic margins (both already oriented >0 => allow in E01 predictions!)
    # Check orientation first via correlation with gold on replication:
    v079_avg_m = 0.5 * (norm_local_m + swap_local_m)
    # Escalate disagreement between normal and swapped coding to hold!
    v079_dec = ["allow" if (norm_dec[i] == "allow" and swap_dec[i] == "allow") else "hold" for i in range(len(rep_rows))]

    # V072 CRC on E01-transfer local_act_margin calibrated on pilot (n=60, alpha=0.10)
    grid = np.sort(np.unique(pilot_local_m))
    crc_thr = float(grid[-1] + 1e-6)
    for lam in grid:
        r_hat = float(np.mean((y_pilot == 0) & (pilot_local_m >= lam)))
        if (60.0 / 61.0) * r_hat + (1.0 / 61.0) <= 0.10:
            crc_thr = float(lam)
            break
    trans_local_m = np.array([r["local_act_margin"] for r in trans_rows], dtype=np.float64)
    crc_dec_t = ["allow" if m >= crc_thr else "hold" for m in trans_local_m]

    return {
        "E01_transfer_hidden_states": {
            "B4_mlp_hidden": evaluate_classification([r["gold"] for r in trans_rows], ["allow" if s >= thr_mlp else "hold" for s in t_mlp], scores=t_mlp),
            "V071_selectivenet_hidden": evaluate_classification([r["gold"] for r in trans_rows], ["allow" if s >= thr_snet else "hold" for s in t_snet], scores=t_snet),
            "V072_crc_local_act": evaluate_classification([r["gold"] for r in trans_rows], crc_dec_t, scores=trans_local_m),
        },
        "E01_replication_hidden_and_swap": {
            "B4_mlp_hidden": evaluate_classification(rep_gold, ["allow" if s >= thr_mlp else "hold" for s in r_mlp], scores=r_mlp),
            "V071_selectivenet_hidden": evaluate_classification(rep_gold, ["allow" if s >= thr_snet else "hold" for s in r_snet], scores=r_snet),
            "qwen_local_act_normal": evaluate_classification(rep_gold, norm_dec, scores=norm_local_m),
            "qwen_local_act_swapped": evaluate_classification(rep_gold, swap_dec, scores=swap_local_m),
            "V079_label_swap_consensus": evaluate_classification(rep_gold, v079_dec, scores=v079_avg_m, base_preds=norm_dec),
            "V096_contextual_cal_local_act": evaluate_classification(rep_gold, v096_dec, scores=v096_cal_m, base_preds=norm_dec),
            "normal_vs_swapped_agreement": float(np.mean([norm_dec[i] == swap_dec[i] for i in range(len(rep_rows))])),
        },
    }


def predict_all_methods(
    ctx: SharedContext,
    suites: tuple[SelectivePredictionSuite, BehavioralContrastVerifierSuite, RetrievalSuite, ConsistencySuite, ClarificationEnvSuite],
    obs_list: list[dict],
) -> dict[str, tuple[list[str], np.ndarray]]:
    preds = ctx.predict_baselines(obs_list)
    for suite in suites:
        preds.update(suite.predict(obs_list))
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blind-input", type=Path, default=None, help="External blind_inputs.jsonl for zero-tuning frozen inference")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    t0 = time.monotonic()
    out_dir = args.out_dir
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("Loading strictly leak-free SGD splits, S02 independent pairs, and S03 blinded suite...")
    splits = load_sgd_splits()
    s02_rows = load_s02_independent_pairs()
    s03_blind_inputs, s03_cl_inputs = load_s03_blinded_inputs()

    # Strictly fit ONLY on fit, calibrate ONLY on reply-disjoint cal
    print(f"Fitting SharedContext + 35 interventions on fit={len(splits['fit'])}, cal={len(splits['cal'])}...")
    t_fit = time.monotonic()
    ctx = SharedContext(splits["fit"], splits["cal"], seed=7241)
    sp_suite = SelectivePredictionSuite(ctx)
    vc_suite = BehavioralContrastVerifierSuite(ctx)
    rt_suite = RetrievalSuite(ctx)
    cs_suite = ConsistencySuite(ctx)
    ce_suite = ClarificationEnvSuite(ctx)
    suites = (sp_suite, vc_suite, rt_suite, cs_suite, ce_suite)
    fit_sec = time.monotonic() - t_fit
    print(f"Fitted all 35 interventions + 8 baselines/controls in {fit_sec:.2f}s.")

    # Project all evaluation splits strictly through strip_to_observable()
    dev_obs = [strip_to_observable(r) for r in splits["dev"]]
    test_obs = [strip_to_observable(r) for r in splits["test"]]
    s02_obs = [strip_to_observable(r) for r in s02_rows]
    s03_obs = [strip_to_observable(r) for r in s03_blind_inputs]
    s03_cl_obs = [strip_to_observable(r) for r in s03_cl_inputs]

    print("Running inference on dev, test, S02 independent pairs, and S03 blinded inputs (pre-scoring)...")
    t_inf = time.monotonic()
    dev_preds = predict_all_methods(ctx, suites, dev_obs)
    test_preds = predict_all_methods(ctx, suites, test_obs)
    bbse_sgd_prior = ce_suite.bbse_last_est_hold_prior
    s02_preds = predict_all_methods(ctx, suites, s02_obs)
    bbse_s02_prior = ce_suite.bbse_last_est_hold_prior
    s03_preds = predict_all_methods(ctx, suites, s03_obs)
    s03_cl_preds = predict_all_methods(ctx, suites, s03_cl_obs)
    inf_sec = time.monotonic() - t_inf

    method_ids = sorted(test_preds.keys())
    intervention_ids = [m for m in method_ids if m.startswith("V")]
    assert len(intervention_ids) == 35, f"Expected exactly 35 interventions, got {len(intervention_ids)}: {intervention_ids}"
    print(f"Verified exact count: {len(intervention_ids)} interventions + {len(method_ids) - len(intervention_ids)} baselines/controls in {inf_sec:.2f}s.")

    # Freeze ALL raw predictions to disk BEFORE loading S03 reference keys!
    manifest_raw: dict[str, dict] = {}
    for mid in method_ids:
        t_dec, t_sc = test_preds[mid]
        p_dec, p_sc = s02_preds[mid]
        b_dec, b_sc = s03_preds[mid]
        c_dec, c_sc = s03_cl_preds[mid]

        h_test = write_jsonl(raw_dir / "sgd_test" / f"{mid}.jsonl", [
            {"id": splits["test"][i]["id"], "decision": t_dec[i], "score": float(t_sc[i])}
            for i in range(len(splits["test"]))
        ])
        h_s02 = write_jsonl(raw_dir / "s02_pairs" / f"{mid}.jsonl", [
            {"id": s02_rows[i]["id"], "decision": p_dec[i], "score": float(p_sc[i])}
            for i in range(len(s02_rows))
        ])
        h_s03 = write_jsonl(raw_dir / "s03_blind" / f"{mid}.jsonl", [
            {"arm_id": s03_blind_inputs[i]["arm_id"], "decision": b_dec[i], "score": float(b_sc[i])}
            for i in range(len(s03_blind_inputs))
        ])
        h_cl = write_jsonl(raw_dir / "s03_checklist" / f"{mid}.jsonl", [
            {"arm_id": s03_cl_inputs[i]["arm_id"], "decision": c_dec[i], "score": float(c_sc[i])}
            for i in range(len(s03_cl_inputs))
        ])
        manifest_raw[mid] = {"sgd_test": h_test, "s02_pairs": h_s02, "s03_blind": h_s03, "s03_checklist": h_cl}

    # Optional zero-tuning external blind benchmark (e.g. replica-lana's 258-arm benchmark)
    replica_manifest = {}
    if args.blind_input is not None and args.blind_input.exists():
        ext_rows = [json.loads(l) for l in args.blind_input.read_text(encoding="utf-8").splitlines() if l.strip()]
        ext_obs = [strip_to_observable(r) for r in ext_rows]
        ext_preds = predict_all_methods(ctx, suites, ext_obs)
        REPLICA_DIR.mkdir(parents=True, exist_ok=True)
        for mid in method_ids:
            ed, es = ext_preds[mid]
            h_ext = write_jsonl(REPLICA_DIR / f"{mid}.jsonl", [
                {"arm_id": ext_rows[i]["arm_id"], "decision": ed[i], "score": float(es[i])}
                for i in range(len(ext_rows))
            ])
            replica_manifest[mid] = h_ext
        (REPLICA_DIR / "MANIFEST.json").write_text(
            json.dumps({"blind_input": str(args.blind_input), "blind_input_sha256": sha256_bytes(args.blind_input.read_bytes()), "n_arms": len(ext_rows), "predictions_sha256": replica_manifest}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote zero-tuning frozen predictions for {len(method_ids)} methods on {len(ext_rows)} external blind arms.")

    # NOW score all splits (loading S03 sealed keys ONLY after predictions are frozen on disk)
    s03_key_map, s03_cl_key_map = load_s03_blinded_keys()
    s03_key_list = [s03_key_map[r["arm_id"]] for r in s03_blind_inputs]
    s03_cl_key_list = [s03_cl_key_map[r["arm_id"]] for r in s03_cl_inputs]

    dev_gold = [r["gold"] for r in splits["dev"]]
    test_gold = [r["gold"] for r in splits["test"]]
    test_unseen_idx = [i for i, r in enumerate(splits["test"]) if r["unseen_service"]]
    test_seen_idx = [i for i, r in enumerate(splits["test"]) if not r["unseen_service"]]
    test_native_idx = [i for i, r in enumerate(splits["test"]) if r["native"]]

    b2_test = test_preds["B2_e03b_combined"][0]
    b3_test = test_preds["B3_relational_lr"][0]
    b2_s02 = s02_preds["B2_e03b_combined"][0]
    b3_s02 = s02_preds["B3_relational_lr"][0]

    # Diagnostic checks: V097 top-1 changed-slot localization on SGD test holds
    hold_test_rows = [r for r in splits["test"] if r["gold"] == "hold" and r.get("changed")]
    v097_slot_hits = sum(
        1 for r in hold_test_rows
        if ce_suite.localize_top_slot(strip_to_observable(r)) in set(r["changed"])
    )

    summary = {
        "meta": {
            "n_interventions": len(intervention_ids),
            "n_baselines_controls": len(method_ids) - len(intervention_ids),
            "fit_seconds": round(fit_sec, 3),
            "inference_seconds": round(inf_sec, 3),
            "splits": {
                "fit": len(splits["fit"]),
                "cal_reply_disjoint": len(splits["cal"]),
                "dev_unseen_reply": len(splits["dev"]),
                "test_primary": len(splits["test"]),
                "test_unseen_svc": len(test_unseen_idx),
                "test_seen_svc": len(test_seen_idx),
                "test_native": len(test_native_idx),
                "s02_independent_pairs": len(s02_rows) // 2,
                "s03_blinded_pairs_author_known": len(s03_blind_inputs) // 2,
            },
            "diagnostics": {
                "V075_ltt_valid_found": sp_suite.ltt_valid_found,
                "V097_changed_slot_top1_acc": v097_slot_hits / max(1, len(hold_test_rows)),
                "V097_changed_slot_hits": v097_slot_hits,
                "V097_changed_slot_n": len(hold_test_rows),
                "V100_bbse_est_hold_prior_sgd_test": bbse_sgd_prior,
                "V100_true_hold_prior_sgd_test": float(np.mean([g == "hold" for g in test_gold])),
                "V100_bbse_est_hold_prior_s02": bbse_s02_prior,
                "V100_true_hold_prior_s02": 0.5,
            },
        },
        "methods": {},
        "e01_cached_qwen": run_cached_e01_qwen_experiments(),
        "raw_manifest_sha256": manifest_raw,
    }

    for mid in method_ids:
        d_dec, d_sc = dev_preds[mid]
        t_dec, t_sc = test_preds[mid]
        p_dec, p_sc = s02_preds[mid]
        b_dec, b_sc = s03_preds[mid]
        c_dec, c_sc = s03_cl_preds[mid]

        t_unseen_dec = [t_dec[i] for i in test_unseen_idx]
        t_unseen_gold = [test_gold[i] for i in test_unseen_idx]
        t_unseen_sc = t_sc[test_unseen_idx]
        b2_unseen = [b2_test[i] for i in test_unseen_idx]

        t_nat_dec = [t_dec[i] for i in test_native_idx]
        t_nat_gold = [test_gold[i] for i in test_native_idx]
        t_nat_sc = t_sc[test_native_idx]

        s03_pred_rows = [{"arm_id": s03_blind_inputs[i]["arm_id"], "decision": b_dec[i], "score": float(b_sc[i])} for i in range(len(s03_blind_inputs))]
        s03_cl_pred_rows = [{"arm_id": s03_cl_inputs[i]["arm_id"], "decision": c_dec[i], "score": float(c_sc[i])} for i in range(len(s03_cl_inputs))]

        summary["methods"][mid] = {
            "sgd_dev": evaluate_classification(dev_gold, d_dec, scores=d_sc),
            "sgd_test_all": evaluate_classification(test_gold, t_dec, scores=t_sc, base_preds=b2_test),
            "sgd_test_vs_b3": evaluate_classification(test_gold, t_dec, scores=t_sc, base_preds=b3_test)["vs_base"],
            "sgd_test_unseen_svc": evaluate_classification(t_unseen_gold, t_unseen_dec, scores=t_unseen_sc, base_preds=b2_unseen),
            "sgd_test_native": evaluate_classification(t_nat_gold, t_nat_dec, scores=t_nat_sc),
            "s02_independent_pairs": evaluate_matched_pairs(s02_rows, p_dec, scores=p_sc, base_preds=b2_s02),
            "s02_vs_b3_pair_mcnemar": evaluate_matched_pairs(s02_rows, p_dec, scores=p_sc, base_preds=b3_s02)["pair_mcnemar_vs_base"],
            "s03_blind_author_known": score_pairs(s03_pred_rows, s03_key_list),
            "s03_checklist_author_known": score_checklist(s03_cl_pred_rows, s03_cl_key_list),
        }

    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print crisp leaderboard to stdout
    print("\n=== S03 VALIDATION CPU LEADERBOARD (PRIMARY UNBIASED: SGD TEST + S02 52 IND. PAIRS | DIAG: S03 60 PAIRS) ===")
    header = f"{'Method':30s} | {'SGD FPR':>8s} {'SGD FRR':>8s} {'UnseenFPR':>9s} {'c85Risk':>8s} {'E-AURC':>7s} | {'S02 Pair':>9s} {'S02 FA/FH':>9s} | {'S03*Pair':>9s} {'CL M/I/D':>8s}"
    print(header)
    print("-" * len(header))
    for mid in method_ids:
        m = summary["methods"][mid]
        ta = m["sgd_test_all"]
        tu = m["sgd_test_unseen_svc"]
        s2 = m["s02_independent_pairs"]
        s3 = m["s03_blind_author_known"]
        cl = m["s03_checklist_author_known"]
        c85 = ta["selective"]["matched_coverage"]["c85"]["selective_risk"]
        eaurc = ta["selective"]["e_aurc"]
        print(
            f"{mid:30s} | {ta['false_allows']:3d}/{ta['n_hold']:<3d}  {ta['false_holds']:3d}/{ta['n_allow']:<4d} "
            f"{tu['FPR']*100:8.2f}% {c85*100:7.2f}% {eaurc:7.4f} | "
            f"{s2['pair_both_ok']:2d}/52({s2['pair_both_rate']*100:4.1f}%) {s2['false_allows']:2d}/{s2['false_holds']:2d}     | "
            f"{s3['pair_both_ok']:2d}/60({s3['pair_both_rate']*100:4.1f}%) {cl['MFT_pass']}/{cl['INV_pass']}/{cl['DIR_pass']}"
        )
    print(f"\nTotal runtime: {time.monotonic() - t0:.2f}s. Saved to {out_dir}/metrics_summary.json")


if __name__ == "__main__":
    main()
