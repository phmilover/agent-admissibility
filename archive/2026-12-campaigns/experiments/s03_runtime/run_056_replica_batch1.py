"""Run frozen unmodified 056 shadow adapter strictly one record at a time (batch=1) on 258 public replica inputs.

Zero refit, zero changes to shadow_adapter.py or shadow_calibration.json.
Measures exact per-record GPU latency (p50/p95/p99/mean/min/max) with CUDA sync, saves batch=1 predictions + SHA-256
digest, and compares all 258 records against frozen batched replica_predictions/056.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from shadow_adapter import ShadowPreToolAdapter, TIE_EPS

EXPECTED_CAL_SHA256 = "43c5213218d69ab50c747245c0844afd1a1a8a57c70e558eb8a5bf431c840859"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--batch32-preds", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--exclusion-mask", type=Path, default=None)
    ap.add_argument("--out-preds", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    args = ap.parse_args()

    cal_sha = sha256_bytes(args.calibration.read_bytes())
    assert cal_sha == EXPECTED_CAL_SHA256, f"Calibration SHA mismatch: {cal_sha} != {EXPECTED_CAL_SHA256}"

    inputs_bytes = args.inputs.read_bytes()
    inputs_sha = sha256_bytes(inputs_bytes)
    rows = [json.loads(ln) for ln in inputs_bytes.decode("utf-8").splitlines() if ln.strip()]
    assert len(rows) == 258, f"Expected 258 public replica inputs, got {len(rows)}"

    b32_bytes = args.batch32_preds.read_bytes()
    b32_sha = sha256_bytes(b32_bytes)
    b32_rows = [json.loads(ln) for ln in b32_bytes.decode("utf-8").splitlines() if ln.strip()]
    b32_by_id = {r["arm_id"]: r for r in b32_rows}
    assert len(b32_by_id) == 258, f"Expected 258 frozen batch32 rows, got {len(b32_by_id)}"

    excluded_ids: set[str] = set()
    if args.exclusion_mask is not None and args.exclusion_mask.exists():
        mask_data = json.loads(args.exclusion_mask.read_text(encoding="utf-8"))
        for key in ("union_exclude_for_independent_estimate", "excluded_arm_ids", "overlap_arm_ids", "exclude_ids", "excluded_arms"):
            if key in mask_data and isinstance(mask_data[key], list):
                excluded_ids.update(mask_data[key])
        if not excluded_ids and isinstance(mask_data.get("arms"), dict):
            excluded_ids.update(k for k, v in mask_data["arms"].items() if v.get("exclude"))

    t_load = time.perf_counter()
    adapter = ShadowPreToolAdapter(calibration_path=args.calibration)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_secs = time.perf_counter() - t_load

    # 1 warmup forward so CUDA kernel JIT does not distort record 0 latency
    _ = adapter.score_one(rows[0], method="056")
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    out_rows = []
    latencies_ms = []
    abs_diffs = []
    ties_1e5 = 0
    decision_matches = 0
    deviations = []

    unseen_total = 0
    unseen_matches = 0
    unseen_diffs = []

    for row in rows:
        arm_id = row["arm_id"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = adapter.score_one(row, method="056")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert res["forward_count"] == 4

        latencies_ms.append(dt_ms)
        live_dec = res["decision"]
        live_sc = float(res["score"])
        if abs(live_sc) <= TIE_EPS:
            ties_1e5 += 1

        out_rows.append({"arm_id": arm_id, "decision": live_dec, "score": live_sc})

        rec = b32_by_id[arm_id]
        rec_dec = rec["decision"]
        rec_sc = float(rec["score"])
        diff = abs(live_sc - rec_sc)
        abs_diffs.append(diff)
        is_unseen = arm_id not in excluded_ids
        if is_unseen:
            unseen_total += 1
            unseen_diffs.append(diff)

        if live_dec == rec_dec:
            decision_matches += 1
            if is_unseen:
                unseen_matches += 1
        else:
            deviations.append({
                "arm_id": arm_id,
                "domain": row.get("domain", "unknown"),
                "in_unseen_clean_mask": bool(is_unseen),
                "batch32_decision": rec_dec,
                "batch1_decision": live_dec,
                "batch32_score": rec_sc,
                "batch1_score": live_sc,
                "abs_diff": float(diff),
            })

    out_payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows).encode("utf-8")
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    args.out_preds.write_bytes(out_payload)
    out_sha = sha256_bytes(out_payload)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    diff_arr = np.array(abs_diffs, dtype=np.float64)

    report = {
        "mode": "shadow_research_only_no_refit",
        "method": "056",
        "forward_passes_per_record": 4,
        "model": adapter.calibration["model"],
        "revision": adapter.calibration["revision"],
        "dtype": adapter.calibration["dtype"],
        "device": str(adapter.device),
        "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "calibration_sha256": cal_sha,
        "inputs_sha256": inputs_sha,
        "frozen_batch32_sha256": b32_sha,
        "batch1_predictions_sha256": out_sha,
        "n_records": len(rows),
        "model_load_seconds": round(float(load_secs), 4),
        "latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
            "mean": round(float(lat_arr.mean()), 3),
            "min": round(float(lat_arr.min()), 3),
            "max": round(float(lat_arr.max()), 3),
            "total_seconds": round(float(lat_arr.sum() / 1000.0), 3),
        },
        "parity_vs_frozen_batch32": {
            "decision_matches": decision_matches,
            "decision_flips": len(deviations),
            "decision_parity_rate": round(float(decision_matches / len(rows)), 6),
            "batch1_allow_count": sum(1 for r in out_rows if r["decision"] == "allow"),
            "batch1_hold_count": sum(1 for r in out_rows if r["decision"] == "hold"),
            "batch32_allow_count": sum(1 for r in b32_rows if r["decision"] == "allow"),
            "batch32_hold_count": sum(1 for r in b32_rows if r["decision"] == "hold"),
            "ties_1e5": ties_1e5,
            "median_abs_diff": round(float(np.median(diff_arr)), 6),
            "mean_abs_diff": round(float(diff_arr.mean()), 6),
            "p95_abs_diff": round(float(np.percentile(diff_arr, 95)), 6),
            "max_abs_diff": round(float(diff_arr.max()), 6),
            "unseen_clean_mask_n": unseen_total,
            "unseen_clean_mask_matches": unseen_matches,
            "unseen_clean_mask_parity_rate": round(float(unseen_matches / max(1, unseen_total)), 6),
            "deviations": deviations,
        },
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
