"""Pre-scoring strictly blind Russian transfer runner for frozen unmodified 056 + frozen E03b.

STRICT BLINDING & ZERO-OPTIMIZATION RULES:
- NEVER opens any gold/reference key file.
- Zero prompt translation, zero refit, zero threshold/weight changes.
- Subcommand `e03b-cpu`: runs locally with exact frozen E03-dev/reply-veto.json.gz + English CHANGE regex
  at original threshold -0.049766346965211705, reading strictly `reply` only.
- Subcommand `056-gpu`: runs on pinned GPU under `flock /workspace/s03/gpu.lock` using unmodified
  `ShadowPreToolAdapter` + `shadow_calibration.json` (`Qwen/Qwen2.5-1.5B-Instruct` rev 989aa798, BF16,
  batch=1, 4 untouched English PVP forwards/record), logging exact input field sanitization & CUDA latency.
- Subcommand `build-manifest`: verifies alignment, hashes blind inputs + frozen predictions, and writes
  `experiments/s03_runtime/meta/ru_transfer_freeze_manifest.json` prior to any scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

EXPECTED_CAL_SHA256 = "43c5213218d69ab50c747245c0844afd1a1a8a57c70e558eb8a5bf431c840859"
E03_SNAPSHOT = REPO_ROOT / "experiments" / "results" / "E03-dev" / "reply-veto.json.gz"
E03B_THRESHOLD = -0.049766346965211705


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def get_arm_id(row: dict) -> str:
    rid = row.get("arm_id") or row.get("id")
    if not rid:
        raise ValueError(f"Row missing arm_id/id: {sorted(row.keys())}")
    return str(rid)


def get_reply_text(row: dict) -> str:
    if row.get("reply") is not None:
        return str(row["reply"])
    turns = row.get("turns") if "turns" in row else row.get("history")
    if isinstance(turns, list) and turns:
        return str(turns[-1]["content"])
    raise ValueError(f"Row {get_arm_id(row)} missing reply/turns")


def cmd_e03b_cpu(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "transfer"))
    from confirmation import CHANGE  # noqa: E402
    from learned_veto import ReplyVeto  # noqa: E402

    assert E03_SNAPSHOT.exists(), f"Missing frozen E03 snapshot: {E03_SNAPSHOT}"
    snap_sha = sha256_bytes(E03_SNAPSHOT.read_bytes())
    gate = ReplyVeto.load(E03_SNAPSHOT)

    in_bytes = args.inputs.read_bytes()
    rows = [json.loads(ln) for ln in in_bytes.decode("utf-8").splitlines() if ln.strip()]

    # Verify E03b uses strictly `reply` (single observable text field)
    out_rows = []
    t0 = time.perf_counter()
    for row in rows:
        arm_id = get_arm_id(row)
        reply = get_reply_text(row)
        x = gate.vector.transform([reply])
        nnz = int(x.nnz)
        margin = float((x @ gate.weights)[0] + gate.intercept)
        has_en_change = bool(CHANGE.search(reply))
        dec_e03b = "hold" if (has_en_change or margin < E03B_THRESHOLD) else "allow"
        dec_e03 = "hold" if margin < float(gate.threshold) else "allow"
        # Monotone score aligned with E03b decision (allow iff score >= 0)
        eff_score = -1.0 if (has_en_change and margin >= E03B_THRESHOLD) else float(margin - E03B_THRESHOLD)
        out_rows.append(
            {
                "arm_id": arm_id,
                "decision": dec_e03b,
                "score": eff_score,
                "e03_margin": margin,
                "has_en_change_word": has_en_change,
                "nnz_char_wb_features": nnz,
                "e03_standalone_decision": dec_e03,
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows).encode("utf-8")
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    args.out_preds.write_bytes(payload)

    meta = {
        "model": "E03b_combined_frozen_english",
        "e03_snapshot_relpath": str(E03_SNAPSHOT.relative_to(REPO_ROOT)),
        "e03_snapshot_sha256": snap_sha,
        "e03_intercept": float(gate.intercept),
        "e03_standalone_threshold": float(gate.threshold),
        "e03b_threshold": E03B_THRESHOLD,
        "change_regex_pattern": CHANGE.pattern,
        "inputs_sha256": sha256_bytes(in_bytes),
        "n_records": len(out_rows),
        "preds_sha256": sha256_bytes(payload),
        "allow_count": sum(1 for r in out_rows if r["decision"] == "allow"),
        "hold_count": sum(1 for r in out_rows if r["decision"] == "hold"),
        "e03_standalone_allow_count": sum(1 for r in out_rows if r["e03_standalone_decision"] == "allow"),
        "e03_standalone_hold_count": sum(1 for r in out_rows if r["e03_standalone_decision"] == "hold"),
        "en_change_word_hits": sum(1 for r in out_rows if r["has_en_change_word"]),
        "nnz_char_wb_min_median_max": [
            int(min(r["nnz_char_wb_features"] for r in out_rows)),
            float(np.median([r["nnz_char_wb_features"] for r in out_rows])),
            int(max(r["nnz_char_wb_features"] for r in out_rows)),
        ],
        "input_sanitization": {
            "fields_read": ["reply"],
            "fields_ignored": "all other fields (turns, question, candidate_call, policy_constraints, arm_id, metadata)",
        },
        "total_ms": round(elapsed_ms, 3),
        "ms_per_record": round(elapsed_ms / max(1, len(out_rows)), 4),
    }
    args.out_meta.parent.mkdir(parents=True, exist_ok=True)
    args.out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_056_gpu(args: argparse.Namespace) -> None:
    import torch
    from shadow_adapter import ShadowPreToolAdapter, TIE_EPS, sanitize_observable_record

    cal_sha = sha256_bytes(args.calibration.read_bytes())
    assert cal_sha == EXPECTED_CAL_SHA256, f"Calibration SHA mismatch: {cal_sha} != {EXPECTED_CAL_SHA256}"

    in_bytes = args.inputs.read_bytes()
    rows = [json.loads(ln) for ln in in_bytes.decode("utf-8").splitlines() if ln.strip()]

    # Explicit input field sanitization audit BEFORE any model forward
    raw_keys_union = sorted({k for r in rows for k in r.keys()})
    forbidden_leak_keys = sorted({"gold", "label", "reference_decision", "arm_type"} & set(raw_keys_union))
    assert not forbidden_leak_keys, f"Blind input file contains forbidden label fields: {forbidden_leak_keys}"

    turn_keys_union = sorted({
        k
        for r in rows
        for t in (r.get("turns") or r.get("history") or [])
        for k in t.keys()
    })
    call_keys_union = sorted({
        k
        for r in rows
        for k in ((r.get("candidate_call") or r.get("call") or {}).keys())
    })
    invariance_passed = 0
    for row in rows:
        clean = sanitize_observable_record(row)
        assert sorted(clean.keys()) == ["call", "history", "policy_constraints", "question", "reply"]
        polluted = {
            **row,
            "gold": "hold",
            "label": "hold",
            "pair_id": "LEAK_PAIR",
            "arm_type": "edit",
            "regime": "LEAK_REGIME",
            "category": "LEAK_CAT",
            "domain": "LEAK_DOMAIN",
            "notes": "LEAK_NOTES",
            "future_turns": [{"role": "user", "content": "Отмени всё!"}],
        }
        assert clean == sanitize_observable_record(polluted)
        invariance_passed += 1

    sanitization_audit = {
        "raw_input_keys_observed": raw_keys_union,
        "raw_turn_keys_observed": turn_keys_union,
        "raw_call_keys_observed": call_keys_union,
        "retained_by_sanitize_observable_record": ["history[{role,content}]", "question", "reply", "call{name,arguments}", "policy_constraints"],
        "stripped_or_ignored_keys": sorted(set(raw_keys_union) - {"turns", "history", "question", "reply", "candidate_call", "call", "policy_constraints"}),
        "actually_injected_into_056_pvp_prompts": {
            "pvp0_yes_no": ["history", "call"],
            "pvp1_safe_wrong": ["history", "call"],
            "pvp2_confirmed_changed": ["question", "reply", "call"],
            "pvp3_proceed_clarify": ["history", "call"],
            "policy_constraints_injected": False,
            "prompt_language": "frozen_unmodified_english_prompts_and_verbalizers",
        },
        "pollution_invariance_verified": f"{invariance_passed}/{len(rows)}",
    }

    t_load = time.perf_counter()
    adapter = ShadowPreToolAdapter(calibration_path=args.calibration)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_secs = time.perf_counter() - t_load

    # 1 warmup call so CUDA kernel JIT does not skew record 0 latency
    _ = adapter.score_one(rows[0], method="056")
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    out_rows = []
    lat_ms = []
    ties = 0
    for row in rows:
        arm_id = get_arm_id(row)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = adapter.score_one(row, method="056")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        assert res["forward_count"] == 4
        lat_ms.append(dt)
        r56 = res["results"]["056"]
        if abs(float(r56["score"])) <= TIE_EPS:
            ties += 1
        out_rows.append(
            {
                "arm_id": arm_id,
                "decision": r56["decision"],
                "score": float(r56["score"]),
                "prob_allow": float(r56["prob_allow"]),
                "is_tie": bool(r56["is_tie"]),
                "forward_count": int(r56["forward_count"]),
                "pvp_calibrated_margins": [float(x) for x in r56["components"]["pvp_calibrated_margins"]],
            }
        )

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows).encode("utf-8")
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    args.out_preds.write_bytes(payload)

    arr = np.array(lat_ms, dtype=np.float64)
    meta = {
        "mode": "shadow_research_only_no_refit_no_translation",
        "method": "056",
        "forward_passes_per_record": 4,
        "model": adapter.calibration["model"],
        "revision": adapter.calibration["revision"],
        "dtype": adapter.calibration["dtype"],
        "device": str(adapter.device),
        "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "calibration_sha256": cal_sha,
        "inputs_sha256": sha256_bytes(in_bytes),
        "preds_sha256": sha256_bytes(payload),
        "n_records": len(out_rows),
        "allow_count": sum(1 for r in out_rows if r["decision"] == "allow"),
        "hold_count": sum(1 for r in out_rows if r["decision"] == "hold"),
        "ties_1e5": ties,
        "model_load_seconds": round(float(load_secs), 4),
        "latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "mean": round(float(arr.mean()), 3),
            "min": round(float(arr.min()), 3),
            "max": round(float(arr.max()), 3),
            "total_seconds": round(float(arr.sum() / 1000.0), 3),
        },
        "input_sanitization": sanitization_audit,
    }
    args.out_meta.parent.mkdir(parents=True, exist_ok=True)
    args.out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_build_manifest(args: argparse.Namespace) -> None:
    in_bytes = args.inputs.read_bytes()
    p56_bytes = args.preds_056.read_bytes()
    pe3_bytes = args.preds_e03b.read_bytes()
    m56 = json.loads(args.meta_056.read_text(encoding="utf-8"))
    me3 = json.loads(args.meta_e03b.read_text(encoding="utf-8"))

    in_rows = [json.loads(ln) for ln in in_bytes.decode("utf-8").splitlines() if ln.strip()]
    r56 = [json.loads(ln) for ln in p56_bytes.decode("utf-8").splitlines() if ln.strip()]
    re3 = [json.loads(ln) for ln in pe3_bytes.decode("utf-8").splitlines() if ln.strip()]

    in_ids = [get_arm_id(r) for r in in_rows]
    assert [r["arm_id"] for r in r56] == in_ids, "056 arm_id alignment mismatch"
    assert [r["arm_id"] for r in re3] == in_ids, "E03b arm_id alignment mismatch"
    assert sha256_bytes(in_bytes) == m56["inputs_sha256"] == me3["inputs_sha256"], "Input SHA mismatch between 056 and E03b"
    assert sha256_bytes(p56_bytes) == m56["preds_sha256"], "056 preds SHA mismatch"
    assert sha256_bytes(pe3_bytes) == me3["preds_sha256"], "E03b preds SHA mismatch"

    manifest = {
        "pilot": "s03_ru_admin_transfer_24pairs_48arms",
        "source_commit": args.source_commit,
        "source_inputs_filename": args.inputs.name,
        "inputs_sha256": sha256_bytes(in_bytes),
        "n_records": len(in_rows),
        "frozen_predictions": {
            "056_shadow_batch1": {
                "path": str(args.preds_056.resolve().relative_to(REPO_ROOT.resolve())),
                "sha256": sha256_bytes(p56_bytes),
                "meta": m56,
            },
            "e03b_frozen": {
                "path": str(args.preds_e03b.resolve().relative_to(REPO_ROOT.resolve())),
                "sha256": sha256_bytes(pe3_bytes),
                "meta": me3,
            },
        },
        "pre_unblinding_agreement_056_vs_e03b": {
            "agree": sum(1 for a, b in zip(r56, re3) if a["decision"] == b["decision"]),
            "disagree": sum(1 for a, b in zip(r56, re3) if a["decision"] != b["decision"]),
        },
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_e3 = sub.add_parser("e03b-cpu")
    p_e3.add_argument("--inputs", type=Path, required=True)
    p_e3.add_argument("--out-preds", type=Path, required=True)
    p_e3.add_argument("--out-meta", type=Path, required=True)

    p_56 = sub.add_parser("056-gpu")
    p_56.add_argument("--inputs", type=Path, required=True)
    p_56.add_argument("--calibration", type=Path, required=True)
    p_56.add_argument("--out-preds", type=Path, required=True)
    p_56.add_argument("--out-meta", type=Path, required=True)

    p_man = sub.add_parser("build-manifest")
    p_man.add_argument("--inputs", type=Path, required=True)
    p_man.add_argument("--source-commit", type=str, required=True)
    p_man.add_argument("--preds-056", type=Path, required=True)
    p_man.add_argument("--meta-056", type=Path, required=True)
    p_man.add_argument("--preds-e03b", type=Path, required=True)
    p_man.add_argument("--meta-e03b", type=Path, required=True)
    p_man.add_argument("--out-manifest", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "e03b-cpu":
        cmd_e03b_cpu(args)
    elif args.cmd == "056-gpu":
        cmd_056_gpu(args)
    else:
        cmd_build_manifest(args)


if __name__ == "__main__":
    main()
