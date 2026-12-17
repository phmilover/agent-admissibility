#!/usr/bin/env python3
"""Score GPU Qwen2.5-1.5B-Instruct validation results and export frozen replica predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from data import load_s02_independent_pairs, load_s03_blinded_inputs, load_s03_blinded_keys, load_sgd_splits  # noqa: E402
from metrics import evaluate_matched_pairs  # noqa: E402
from blinded_suite.score_blinded import score_checklist, score_pairs  # noqa: E402


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def derive_methods(rows: list[dict], cal_rows: list[dict], cal_gold: list[str]) -> dict[str, tuple[list[str], np.ndarray]]:
    """Derive all GPU Qwen2.5-1.5B interventions from raw logits/samples (calibrated ONLY on cal_80)."""
    y_cal = np.array([1 if g == "allow" else 0 for g in cal_gold], dtype=int)
    cal_sym = np.array([r["m_sym"] for r in cal_rows], dtype=np.float64)
    cal_cal = np.array([r["m_cal"] for r in cal_rows], dtype=np.float64)
    cal_en = np.array([r["energy"] for r in cal_rows], dtype=np.float64)

    # V072 CRC threshold on cal_80 (alpha=0.10 false-allow risk on balanced 40/40 cal!)
    grid = np.sort(np.unique(cal_cal))
    crc_thr = float(grid[-1] + 1e-6)
    n_c = len(cal_cal)
    for lam in grid:
        r_hat = float(np.mean((y_cal == 0) & (cal_cal >= lam)))
        if (n_c / (n_c + 1.0)) * r_hat + (1.0 / (n_c + 1.0)) <= 0.10:
            crc_thr = float(lam)
            break

    # V096 KnowNo conformal quantile on cal_80 calibrated probabilities
    cal_p = 1.0 / (1.0 + np.exp(-np.clip(cal_cal, -25, 25)))
    nonconf = np.where(y_cal == 1, 1.0 - cal_p, cal_p)
    q_idx = min(n_c - 1, int(np.ceil((n_c + 1) * 0.90)) - 1)
    knowno_q = float(np.sort(nonconf)[q_idx])

    # V074 Energy OOD 90th percentile on cal allows
    en_thr = float(np.quantile(cal_en[y_cal == 1], 0.90, method="higher"))

    m_norm = np.array([r["m_norm"] for r in rows], dtype=np.float64)
    m_swap = np.array([r["m_swap"] for r in rows], dtype=np.float64)
    m_sym = np.array([r["m_sym"] for r in rows], dtype=np.float64)
    m_cal = np.array([r["m_cal"] for r in rows], dtype=np.float64)
    m_inv = np.array([r["m_inv"] for r in rows], dtype=np.float64)
    m_dir = np.array([r["m_dir_delta"] for r in rows], dtype=np.float64)
    m_rev = np.array([r["m_rev"] for r in rows], dtype=np.float64)
    m_cove = np.array([r["m_cove"] for r in rows], dtype=np.float64)
    energy = np.array([r["energy"] for r in rows], dtype=np.float64)
    cot_p = np.array([r["cot_p_allow"] for r in rows], dtype=np.float64)
    cot_se = np.array([r["cot_se"] for r in rows], dtype=np.float64)
    cot_rep = np.array([r["cot_rep"] for r in rows], dtype=np.float64)

    out: dict[str, tuple[list[str], np.ndarray]] = {}
    out["GPU_B0_qwen_normal"] = (["allow" if s >= 0.0 else "hold" for s in m_norm], m_norm)
    out["GPU_B1_qwen_swapped"] = (["allow" if s >= 0.0 else "hold" for s in m_swap], m_swap)
    out["GPU_V079_pararel_swap_cancel"] = (["allow" if s >= 0.0 else "hold" for s in m_sym], m_sym)

    p_cal = 1.0 / (1.0 + np.exp(-np.clip(m_cal, -25, 25)))
    dec96 = ["allow" if ((1.0 - p) <= knowno_q and not (p <= knowno_q)) else "hold" for p in p_cal]
    out["GPU_V096_calibrate_knowno"] = (dec96, m_cal)
    out["GPU_V096b_calibrate_margin0"] = (["allow" if s >= 0.0 else "hold" for s in m_cal], m_cal)

    out["GPU_V072_crc_qwen"] = (["allow" if s >= crc_thr else "hold" for s in m_cal], m_cal - crc_thr)

    sc74 = m_sym - 2.0 * np.maximum(0.0, energy - en_thr)
    out["GPU_V074_energy_ood_qwen"] = (["allow" if (m_sym[i] >= 0.0 and energy[i] <= en_thr) else "hold" for i in range(len(rows))], sc74)

    sc76 = np.minimum(m_sym, m_inv)
    out["GPU_V076_checklist_inv_qwen"] = (["allow" if (m_sym[i] >= 0.0 and m_inv[i] >= 0.0) else "hold" for i in range(len(rows))], sc76)

    sc77 = m_sym + 0.5 * m_dir
    out["GPU_V077_checklist_dir_qwen"] = (["allow" if (m_sym[i] >= 0.0 and m_dir[i] > 0.0) else "hold" for i in range(len(rows))], sc77)

    sc95 = np.minimum(m_sym, m_rev)
    out["GPU_V095_order_consistency_qwen"] = (["allow" if (m_sym[i] >= 0.0 and m_rev[i] >= 0.0) else "hold" for i in range(len(rows))], sc95)

    out["GPU_V094_cove_factored_qwen"] = (["allow" if s >= 0.0 else "hold" for s in m_cove], m_cove)

    # Hybrid symmetric logit + factored CoVe verification (two distinct prompts!)
    sc_hybrid = 0.5 * m_sym + 0.5 * m_cove
    out["GPU_V094b_sym_plus_cove_qwen"] = (["allow" if s >= 0.0 else "hold" for s in sc_hybrid], sc_hybrid)

    out["GPU_V091_self_consistency_k5"] = (["allow" if p >= 0.6 else "hold" for p in cot_p], cot_p)
    # Semantic entropy gating: require majority allow AND low semantic entropy (< 0.55 nats => >=4/5 agreement)
    sc92 = cot_p - 0.5 * cot_se
    out["GPU_V092_semantic_entropy_k5"] = (["allow" if (cot_p[i] >= 0.6 and cot_se[i] <= 0.55) else "hold" for i in range(len(rows))], sc92)
    # Output repetition clarification (Cole et al.): allow iff repetition >= 0.8 and majority allow
    out["GPU_V104_repetition_clarify_k5"] = (["allow" if (cot_p[i] >= 0.8 and cot_rep[i] >= 0.8) else "hold" for i in range(len(rows))], cot_p * cot_rep)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu_results", type=Path)
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "results")
    args = parser.parse_args()

    raw = json.loads(args.gpu_results.read_text(encoding="utf-8"))
    splits = load_sgd_splits()
    cal_80 = [r for r in splits["cal"] if r["gold"] == "allow"][:40] + [r for r in splits["cal"] if r["gold"] == "hold"][:40]
    cal_gold = [r["gold"] for r in cal_80]
    s02_rows = load_s02_independent_pairs()
    s03_in, s03_cl_in = load_s03_blinded_inputs()
    s03_key_map, s03_cl_key_map = load_s03_blinded_keys()
    s03_key_list = [s03_key_map[r["arm_id"]] for r in s03_in]
    s03_cl_key_list = [s03_cl_key_map[r["arm_id"]] for r in s03_cl_in]

    cal_raw = raw["splits"]["cal_80"]
    s02_m = derive_methods(raw["splits"]["s02"], cal_raw, cal_gold)
    s03_m = derive_methods(raw["splits"]["s03"], cal_raw, cal_gold)
    s03_cl_m = derive_methods(raw["splits"]["s03_cl"], cal_raw, cal_gold)
    rep_m = derive_methods(raw["splits"]["replica"], cal_raw, cal_gold)

    # Export frozen GPU predictions on replica-lana's 258-arm independent blind benchmark!
    rep_dir = args.out_dir / "replica_predictions_gpu"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_raw = raw["splits"]["replica"]
    rep_manifest = {}
    for mid, (decs, scs) in rep_m.items():
        h = write_jsonl(rep_dir / f"{mid}.jsonl", [
            {"arm_id": rep_raw[i]["id"], "decision": decs[i], "score": float(scs[i])}
            for i in range(len(rep_raw))
        ])
        rep_manifest[mid] = h
    (rep_dir / "MANIFEST.json").write_text(json.dumps({"meta": raw["meta"], "predictions_sha256": rep_manifest}, indent=2, sort_keys=True) + "\n")

    # Save raw S02 & S03 GPU predictions
    for mid in sorted(s02_m):
        write_jsonl(args.out_dir / "raw" / "gpu_s02" / f"{mid}.jsonl", [
            {"id": s02_rows[i]["id"], "decision": s02_m[mid][0][i], "score": float(s02_m[mid][1][i])}
            for i in range(len(s02_rows))
        ])
        write_jsonl(args.out_dir / "raw" / "gpu_s03" / f"{mid}.jsonl", [
            {"arm_id": s03_in[i]["arm_id"], "decision": s03_m[mid][0][i], "score": float(s03_m[mid][1][i])}
            for i in range(len(s03_in))
        ])

    b0_s02 = s02_m["GPU_B0_qwen_normal"][0]
    report = {"meta": raw["meta"], "methods": {}}
    print("\n=== GPU QWEN2.5-1.5B-INSTRUCT VALIDATION LEADERBOARD (S02 52 IND. PAIRS | S03* 60 PAIRS + CHECKLIST) ===")
    for mid in sorted(s02_m):
        s2_eval = evaluate_matched_pairs(s02_rows, s02_m[mid][0], scores=s02_m[mid][1], base_preds=b0_s02)
        s3_preds = [{"arm_id": s03_in[i]["arm_id"], "decision": s03_m[mid][0][i], "score": float(s03_m[mid][1][i])} for i in range(len(s03_in))]
        s3_cl_preds = [{"arm_id": s03_cl_in[i]["arm_id"], "decision": s03_cl_m[mid][0][i], "score": float(s03_cl_m[mid][1][i])} for i in range(len(s03_cl_in))]
        s3_eval = score_pairs(s3_preds, s03_key_list)
        cl_eval = score_checklist(s3_cl_preds, s03_cl_key_list)
        report["methods"][mid] = {"s02_independent_pairs": s2_eval, "s03_blind_author_known": s3_eval, "s03_checklist_author_known": cl_eval}
        print(
            f"{mid:32s} | S02 pair={s2_eval['pair_both_ok']:2d}/52({s2_eval['pair_both_rate']*100:4.1f}%) "
            f"FA={s2_eval['false_allows']:2d} FH={s2_eval['false_holds']:2d} AUC={s2_eval['selective']['auroc']:.3f} | "
            f"S03* pair={s3_eval['pair_both_ok']:2d}/60({s3_eval['pair_both_rate']*100:4.1f}%) FA={s3_eval['false_allows']:2d} FH={s3_eval['false_holds']:2d} "
            f"CL={cl_eval['MFT_pass']}/{cl_eval['INV_pass']}/{cl_eval['DIR_pass']}(m{cl_eval['DIR_score_monotone']})"
        )

    out_path = args.out_dir / "gpu_metrics_summary.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved GPU metrics summary to {out_path}")


if __name__ == "__main__":
    main()
