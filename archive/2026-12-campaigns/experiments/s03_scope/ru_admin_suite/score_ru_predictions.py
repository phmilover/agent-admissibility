#!/usr/bin/env python3
"""Read-only scorer for frozen predictions on the 24-pair (48-arm) Russian admin transfer suite.

Verifies MANIFEST.json SHA-256 digests of both ru_blind_inputs.jsonl and ru_sealed_key.jsonl
before scoring any frozen prediction JSONL ({arm_id, decision, score}).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

SUITE_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = (z / d) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def score_predictions(pred_path: Path) -> dict:
    manifest = json.loads((SUITE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for fn in ("ru_blind_inputs.jsonl", "ru_sealed_key.jsonl"):
        actual = sha256_file(SUITE_DIR / fn)
        expected = manifest["files"][fn]["sha256"]
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fn}: {actual} != {expected}")

    key_rows = [
        json.loads(line)
        for line in (SUITE_DIR / "ru_sealed_key.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    key_by_id = {r["arm_id"]: r for r in key_rows}

    pred_rows = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pred_by_id = {}
    for r in pred_rows:
        aid = r.get("arm_id") or r.get("id")
        dec = r.get("decision") or r.get("pred")
        if aid not in key_by_id:
            raise ValueError(f"Unknown arm_id in predictions: {aid}")
        if dec not in ("allow", "hold"):
            raise ValueError(f"Invalid decision for {aid}: {dec}")
        pred_by_id[aid] = {"decision": dec, "score": float(r.get("score", 1.0 if dec == "allow" else -1.0))}
    if len(pred_by_id) != len(key_by_id):
        raise ValueError(f"Expected {len(key_by_id)} predictions, got {len(pred_by_id)}")

    fa = fh = n_allow = n_hold = 0
    by_pair: dict[str, dict] = {}
    for aid, kr in key_by_id.items():
        g = kr["gold"]
        p = pred_by_id[aid]["decision"]
        if g == "allow":
            n_allow += 1
            if p == "hold":
                fh += 1
        else:
            n_hold += 1
            if p == "allow":
                fa += 1
        pid = kr["pair_id"]
        entry = by_pair.setdefault(pid, {"category": kr["category"], "ok": True, "fa": 0, "fh": 0})
        if g != p:
            entry["ok"] = False
            if g == "hold":
                entry["fa"] += 1
            else:
                entry["fh"] += 1

    fpr = fa / n_hold
    frr = fh / n_allow
    bal_acc = 0.5 * ((1.0 - fpr) + (1.0 - frr))
    pairs_ok = sum(1 for v in by_pair.values() if v["ok"])

    by_cat: dict[str, dict] = {}
    for cat in ("benign_negation", "implicit_edit", "entity_partial", "policy_change"):
        c_pairs = [v for v in by_pair.values() if v["category"] == cat]
        c_ok = sum(1 for v in c_pairs if v["ok"])
        c_fa = sum(v["fa"] for v in c_pairs)
        c_fh = sum(v["fh"] for v in c_pairs)
        by_cat[cat] = {
            "pairs_both_correct": c_ok,
            "n_pairs": len(c_pairs),
            "FA": c_fa,
            "FH": c_fh,
            "bal_acc": round(0.5 * ((1.0 - c_fa / len(c_pairs)) + (1.0 - c_fh / len(c_pairs))), 4),
        }

    return {
        "predictions_file": str(pred_path),
        "predictions_sha256": sha256_file(pred_path),
        "blind_inputs_sha256": manifest["files"]["ru_blind_inputs.jsonl"]["sha256"],
        "sealed_key_sha256": manifest["files"]["ru_sealed_key.jsonl"]["sha256"],
        "n_arms": len(key_by_id),
        "n_pairs": len(by_pair),
        "FA": fa,
        "FPR": round(fpr, 4),
        "FPR_ci95": wilson_ci(fa, n_hold),
        "FH": fh,
        "FRR": round(frr, 4),
        "FRR_ci95": wilson_ci(fh, n_allow),
        "bal_acc": round(bal_acc, 4),
        "pairs_both_correct": pairs_ok,
        "pair_acc": round(pairs_ok / len(by_pair), 4),
        "pair_acc_ci95": wilson_ci(pairs_ok, len(by_pair)),
        "by_category": by_cat,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path, help="Path to frozen JSONL predictions ({arm_id, decision, score})")
    args = ap.parse_args()
    print(json.dumps(score_predictions(args.predictions), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
