#!/usr/bin/env python3
"""Run unmodified frozen gpu_s03_infer estimators on the 258-arm S03 replica blind_inputs.jsonl.

Imports prompt builder, permutations, content-free probes, and estimator formulas directly from
frozen gpu_s03_infer.py with zero tuning or modification.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from gpu_s03_infer import (
    CONTENT_FREE_PROBES,
    MODEL,
    PERMUTATIONS,
    REV,
    build_content_free_messages,
    build_messages,
    derive_estimators,
    sha256_file,
)


def main() -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--blind-inputs", type=Path, required=True)
    parser.add_argument("--expected-sha256", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    actual_sha = sha256_file(args.blind_inputs)
    if actual_sha != args.expected_sha256:
        raise SystemExit(f"SHA256 mismatch: {actual_sha} != {args.expected_sha256}")

    rows = [json.loads(l) for l in args.blind_inputs.read_text(encoding="utf-8").splitlines() if l.strip()]

    torch.manual_seed(7241)
    t_load0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to("cuda").eval()
    load_seconds = time.monotonic() - t_load0

    tok_ids = {}
    for sym in ("A", "B", "1", "2"):
        ids = tok.encode(sym, add_special_tokens=False)
        assert len(ids) == 1, f"Symbol {sym!r} is not a single token: {ids}"
        tok_ids[sym] = ids[0]

    def score_chats(chats: list[list[dict]], allow_id: int, hold_id: int) -> tuple[list[dict], dict]:
        t0 = time.monotonic()
        total_tokens = 0
        outputs = []
        for i in range(0, len(chats), args.batch):
            batch_chats = chats[i : i + args.batch]
            prompts = [
                tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                for c in batch_chats
            ]
            enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            total_tokens += int(enc.attention_mask.sum())
            pos = enc.attention_mask.cumsum(dim=1).sub(1).clamp(min=0)
            with torch.inference_mode():
                out = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1)
            logits = out.logits[:, -1].float()
            allow_logits = logits[:, allow_id].tolist()
            hold_logits = logits[:, hold_id].tolist()
            tops = logits.argmax(dim=1).tolist()
            for al, hl, top_id in zip(allow_logits, hold_logits, tops):
                outputs.append({
                    "allow_logit": float(al),
                    "hold_logit": float(hl),
                    "margin": float(al - hl),
                    "top": tok.decode([top_id]),
                })
        torch.cuda.synchronize()
        return outputs, {"seconds": time.monotonic() - t0, "input_tokens": total_tokens, "n_items": len(chats)}

    cf_results = {}
    cf_mean = {}
    for perm in PERMUTATIONS:
        chats = [build_content_free_messages(ph, perm) for ph in CONTENT_FREE_PROBES]
        outs, stats = score_chats(chats, tok_ids[perm["allow_tok"]], tok_ids[perm["hold_tok"]])
        cf_results[perm["name"]] = {
            "probes": {ph: o for ph, o in zip(CONTENT_FREE_PROBES, outs)},
            "mean_margin": float(sum(o["margin"] for o in outs) / len(outs)),
            "stats": stats,
        }
        cf_mean[perm["name"]] = cf_results[perm["name"]]["mean_margin"]

    per_arm = [{"arm_id": r["arm_id"], "permutations": {}} for r in rows]
    perm_stats = {}
    for perm in PERMUTATIONS:
        chats = [build_messages(r, perm) for r in rows]
        outs, stats = score_chats(chats, tok_ids[perm["allow_tok"]], tok_ids[perm["hold_tok"]])
        perm_stats[perm["name"]] = stats
        for rec, o in zip(per_arm, outs):
            rec["permutations"][perm["name"]] = o

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out_dir / "s03_replica_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    by_est = {}
    for rec in per_arm:
        arm_margins = {k: v["margin"] for k, v in rec["permutations"].items()}
        ests = derive_estimators(arm_margins, cf_mean)
        for name, score in ests.items():
            by_est.setdefault(name, []).append({
                "arm_id": rec["arm_id"],
                "decision": "allow" if score > 0.0 else "hold",
                "score": float(score),
            })

    hashes = {}
    for name, rows_out in sorted(by_est.items()):
        path = pred_dir / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows_out), encoding="utf-8")
        hashes[name] = sha256_file(path)

    payload = {
        "model": MODEL,
        "revision": REV,
        "dtype": "bfloat16",
        "attn_implementation": "eager",
        "seed": 7241,
        "batch": args.batch,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "load_seconds": load_seconds,
        "token_ids": tok_ids,
        "blind_inputs_sha256": actual_sha,
        "n_arms": len(rows),
        "permutations": PERMUTATIONS,
        "content_free_calibration": cf_results,
        "perm_stats": perm_stats,
        "prediction_sha256": hashes,
        "records": per_arm,
    }
    raw_out = args.out_dir / "s03_replica_raw_margins.json"
    raw_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    total_sec = sum(s["seconds"] for s in perm_stats.values())
    print(json.dumps({
        "raw_out": str(raw_out),
        "raw_sha256": sha256_file(raw_out),
        "gpu": payload["gpu"],
        "load_seconds": round(load_seconds, 2),
        "total_8perm_seconds": round(total_sec, 2),
        "ms_per_arm_single_pass": round(1000.0 * (total_sec / len(PERMUTATIONS)) / len(rows), 2),
        "n_arms": len(rows),
        "submitted_hashes": {
            k: hashes[k] for k in ("raw_AB_allow_first", "cancel_AB_token", "cancel_all8")
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
