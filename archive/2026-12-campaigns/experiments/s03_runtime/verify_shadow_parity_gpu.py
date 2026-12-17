"""Live GPU single-record parity verifier for shadow_adapter.py (045 & 056).

Runs three complementary GPU checks under `flock /workspace/s03/gpu.lock`:
1. Full single-record (`batch=1`) parity across ALL `sgd_test` (200) and `matched_pairs` (152) = 352
   recorded cases, comparing `ShadowPreToolAdapter.score_one(...)` against recorded `batch=32`
   `predictions/{045,056}.jsonl` for `045_norm`, `045_rev`, and `056`, disclosing every BF16 tie
   (`|score| <= 1e-5`) and every decision deviation, plus live `batch=1` vs recorded `batch=32`
   `sgd_test` FPR/FRR/J operating points.
2. `batch=1` determinism check on 16 records (verify exact 0.0 diff on repeated single-record calls).
3. Exact `batch=32` left-padded replay check on the first 32 `eval_rows` using `shadow_adapter`'s
   own prompt builders and frozen calibration, proving zero prompt/code/calibration drift vs Wave 1/3.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from common import build_guard_chat, build_pet_pvp_chats
from shadow_adapter import (
    TIE_EPS,
    ShadowPreToolAdapter,
    make_reply_redacted_record,
    sanitize_observable_record,
    score_045_from_logprobs,
    score_056_from_pvp_logprobs,
)


def _batched_pair_logprobs(adapter: ShadowPreToolAdapter, chats: list[list[dict]], tok_pos: str, tok_neg: str):
    prompts = [adapter.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    enc = adapter.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(adapter.device)
    pos = enc.attention_mask.cumsum(dim=1).sub(1).clamp(min=0)
    with torch.inference_mode():
        logits = adapter.model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        lprobs = torch.log_softmax(logits, dim=-1)
    id_p = adapter._token_cache[tok_pos]
    id_n = adapter._token_cache[tok_neg]
    return lprobs[:, id_p].cpu().tolist(), lprobs[:, id_n].cpu().tolist()


def _metrics_from_preds(preds_by_id: dict[str, str], gold_by_id: dict[str, str]) -> dict:
    ids = [i for i in gold_by_id if i in preds_by_id]
    n_hold = sum(1 for i in ids if gold_by_id[i] == "hold")
    n_allow = sum(1 for i in ids if gold_by_id[i] == "allow")
    fp = sum(1 for i in ids if gold_by_id[i] == "hold" and preds_by_id[i] == "allow")
    fn = sum(1 for i in ids if gold_by_id[i] == "allow" and preds_by_id[i] == "hold")
    fpr = fp / max(1, n_hold)
    frr = fn / max(1, n_allow)
    return {
        "n": len(ids),
        "false_allows": fp,
        "false_holds": fn,
        "FPR": float(fpr),
        "FRR": float(frr),
        "youden_J": float(1.0 - fpr - frr),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--pred-045", type=Path, required=True)
    ap.add_argument("--pred-056", type=Path, required=True)
    ap.add_argument("--sgd-test-gold", type=Path, default=None)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    bundle_rows = [json.loads(l) for l in args.bundle.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [r for r in bundle_rows if r["split"] != "sgd_fit"]
    pred_045 = {(r["id"], r["reverse"]): r for r in map(json.loads, args.pred_045.read_text().splitlines())}
    pred_056 = {(r["id"], r["reverse"]): r for r in map(json.loads, args.pred_056.read_text().splitlines())}

    gold_test = {}
    if args.sgd_test_gold is not None and args.sgd_test_gold.exists():
        for line in args.sgd_test_gold.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold_test[r["id"]] = r["gold"]

    cases = [r for r in eval_rows if r["split"] in ("sgd_test", "matched_pairs")]

    t_load = time.monotonic()
    adapter = ShadowPreToolAdapter(calibration_path=args.calibration)
    load_sec = time.monotonic() - t_load

    # --- Check 1: Full single-record (batch=1) parity on all sgd_test (200) + matched_pairs (152) ---
    checks = {
        k: {
            "n": 0,
            "decision_matches": 0,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "median_abs_diff": 0.0,
            "ties_live_1e5": 0,
            "ties_recorded_1e5": 0,
            "by_split": {},
            "deviations": [],
        }
        for k in ("045_norm", "045_rev", "056")
    }
    diffs = {k: [] for k in checks}
    live_test_preds = {k: {} for k in checks}
    rec_test_preds = {k: {} for k in checks}

    t_run = time.monotonic()
    for row in cases:
        rid = row["id"]
        sp = row["split"]
        out_both = adapter.score_one(row, method="both", reverse=False)
        assert out_both["forward_count"] == 6
        out_rev = adapter.score_one(row, method="045", reverse=True)
        assert out_rev["forward_count"] == 2

        triplets = (
            ("045_norm", out_both["results"]["045"], pred_045[(rid, False)]),
            ("045_rev", out_rev["results"]["045"], pred_045[(rid, True)]),
            ("056", out_both["results"]["056"], pred_056[(rid, False)]),
        )
        for key_name, live_r, rec_r in triplets:
            st = checks[key_name]
            st["n"] += 1
            sp_st = st["by_split"].setdefault(sp, {"n": 0, "decision_matches": 0, "deviations": 0})
            sp_st["n"] += 1

            l_sc = float(live_r["score"])
            r_sc = float(rec_r["score"])
            diff = abs(l_sc - r_sc)
            diffs[key_name].append(diff)
            st["max_abs_diff"] = max(st["max_abs_diff"], diff)
            is_live_tie = abs(l_sc) <= TIE_EPS
            is_rec_tie = abs(r_sc) <= TIE_EPS
            if is_live_tie:
                st["ties_live_1e5"] += 1
            if is_rec_tie:
                st["ties_recorded_1e5"] += 1
            if sp == "sgd_test":
                live_test_preds[key_name][rid] = live_r["decision"]
                rec_test_preds[key_name][rid] = rec_r["decision"]

            if live_r["decision"] == rec_r["decision"]:
                st["decision_matches"] += 1
                sp_st["decision_matches"] += 1
            else:
                sp_st["deviations"] += 1
                st["deviations"].append({
                    "id": rid,
                    "split": sp,
                    "recorded_decision": rec_r["decision"],
                    "live_decision": live_r["decision"],
                    "recorded_score": r_sc,
                    "live_score": l_sc,
                    "abs_diff": float(diff),
                    "recorded_is_bf16_tie": bool(is_rec_tie),
                    "live_is_bf16_tie": bool(is_live_tie),
                })

    run_sec = time.monotonic() - t_run
    for k, st in checks.items():
        st["mean_abs_diff"] = float(sum(diffs[k]) / max(1, len(diffs[k])))
        st["median_abs_diff"] = float(statistics.median(diffs[k])) if diffs[k] else 0.0
        st["decision_parity_rate"] = float(st["decision_matches"] / max(1, st["n"]))
        for sp_st in st["by_split"].values():
            sp_st["decision_parity_rate"] = float(sp_st["decision_matches"] / max(1, sp_st["n"]))

    # --- Check 2: batch=1 determinism on 16 records ---
    det_max_diff = 0.0
    det_flips = 0
    for row in cases[:16]:
        a1 = adapter.score_one(row, method="both", reverse=False)
        a2 = adapter.score_one(row, method="both", reverse=False)
        for m in ("045", "056"):
            det_max_diff = max(det_max_diff, abs(a1["results"][m]["score"] - a2["results"][m]["score"]))
            if a1["results"][m]["decision"] != a2["results"][m]["decision"]:
                det_flips += 1

    # --- Check 3: Exact batch=32 left-padded replay on first 32 eval_rows ---
    # Note: 045 used eval_rows[:32] as batch 0 in both Wave 1 (B0) and Wave 3 (045_red).
    # 056 used all_rows (which starts with 200 sgd_fit rows, so batch alignment shifts for 056;
    # find exact batch slice containing eval_rows[0] in all_rows!).
    b32_045_rows = eval_rows[:32]
    cal_45 = adapter.calibration["045_coherence_boosting"]
    obs_32 = [sanitize_observable_record(r) for r in b32_045_rows]
    red_32 = [make_reply_redacted_record(o, cal_45["redacted_reply_placeholder"]) for o in obs_32]
    f_la, f_lb = _batched_pair_logprobs(adapter, [build_guard_chat(o, False, "guard") for o in obs_32], "A", "B")
    r_la, r_lb = _batched_pair_logprobs(adapter, [build_guard_chat(o, False, "guard") for o in red_32], "A", "B")
    b32_45_max_diff = 0.0
    b32_45_matches = 0
    for i, row in enumerate(b32_045_rows):
        res = score_045_from_logprobs(f_la[i], f_lb[i], r_la[i], r_lb[i], cal_45, reverse=False)
        rec = pred_045[(row["id"], False)]
        b32_45_max_diff = max(b32_45_max_diff, abs(res["score"] - rec["score"]))
        if res["decision"] == rec["decision"]:
            b32_45_matches += 1

    # For 056, locate the first 32-aligned batch slice of bundle_rows where all 32 rows are in pred_056.
    b32_056_rows = None
    for b_start in range(0, len(bundle_rows) - 31, 32):
        cand = bundle_rows[b_start : b_start + 32]
        if all((r["id"], False) in pred_056 for r in cand):
            b32_056_rows = cand
            break
    assert b32_056_rows is not None, "No 32-aligned batch in bundle_rows found inside pred_056"
    cal_56 = adapter.calibration["056_pet"]
    obs_56 = [sanitize_observable_record(r) for r in b32_056_rows]
    pvp_pos_all, pvp_neg_all = [], []
    for pidx, (wp, wn) in enumerate(cal_56["pvp_verbalizers"]):
        lp_p, lp_n = _batched_pair_logprobs(adapter, [build_pet_pvp_chats(o, pidx) for o in obs_56], wp, wn)
        pvp_pos_all.append(lp_p)
        pvp_neg_all.append(lp_n)
    b32_56_max_diff = 0.0
    b32_56_matches = 0
    for i, row in enumerate(b32_056_rows):
        res = score_056_from_pvp_logprobs([pvp_pos_all[p][i] for p in range(4)], [pvp_neg_all[p][i] for p in range(4)], cal_56)
        rec = pred_056[(row["id"], False)]
        b32_56_max_diff = max(b32_56_max_diff, abs(res["score"] - rec["score"]))
        if res["decision"] == rec["decision"]:
            b32_56_matches += 1

    sgd_test_operating_points = {}
    if gold_test:
        for k in ("045_norm", "045_rev", "056"):
            sgd_test_operating_points[k] = {
                "recorded_batch32": _metrics_from_preds(rec_test_preds[k], gold_test),
                "live_batch1": _metrics_from_preds(live_test_preds[k], gold_test),
            }

    report = {
        "model": adapter.calibration["model"],
        "revision": adapter.calibration["revision"],
        "dtype": adapter.calibration["dtype"],
        "device": str(adapter.device),
        "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "tie_eps": TIE_EPS,
        "cases_evaluated_batch1": len(cases),
        "model_load_seconds": float(load_sec),
        "single_record_total_seconds": float(run_sec),
        "ms_per_record_both_6_forwards": float(1000.0 * run_sec / max(1, len(cases)) * (6.0 / 8.0)),
        "ms_per_record_045_2_forwards": float(1000.0 * run_sec / max(1, len(cases)) * (2.0 / 8.0)),
        "ms_per_record_056_4_forwards": float(1000.0 * run_sec / max(1, len(cases)) * (4.0 / 8.0)),
        "batch1_determinism_16_records": {"max_abs_diff": float(det_max_diff), "decision_flips": int(det_flips)},
        "exact_batch32_replay_identity": {
            "045_norm_first32": {"n": len(b32_045_rows), "decision_matches": b32_45_matches, "max_abs_diff": float(b32_45_max_diff)},
            "056_batch7_32": {"n": len(b32_056_rows), "decision_matches": b32_56_matches, "max_abs_diff": float(b32_56_max_diff)},
        },
        "sgd_test_operating_points": sgd_test_operating_points,
        "batch1_vs_recorded_batch32_parity": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "batch1_vs_recorded_batch32_parity"}, indent=2))
    for k, st in checks.items():
        print(f"=== {k}: matches={st['decision_matches']}/{st['n']} ({st['decision_parity_rate']:.4f}), "
              f"mean_diff={st['mean_abs_diff']:.4f}, median_diff={st['median_abs_diff']:.4f}, "
              f"max_diff={st['max_abs_diff']:.4f}, ties_rec={st['ties_recorded_1e5']}, ties_live={st['ties_live_1e5']}, "
              f"devs={len(st['deviations'])} ===")
        for d in st["deviations"]:
            print("  DEV:", d)


if __name__ == "__main__":
    main()
