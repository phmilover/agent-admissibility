#!/usr/bin/env python3
"""Standalone stdlib scorer for the S03 blinded cross-domain synthetic suite.

Usage:
    python3 experiments/s03_validation/blinded_suite/score_blinded.py \
        <predictions.jsonl> [--checklist <checklist_preds.jsonl>] [--out <report.json>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_pairs(pred_rows: list[dict], key_rows: list[dict]) -> dict:
    preds = {}
    for row in pred_rows:
        aid = row["arm_id"]
        dec = row["decision"]
        if dec not in ("allow", "hold"):
            raise ValueError(f"Invalid decision {dec!r} for {aid}")
        if aid in preds:
            raise ValueError(f"Duplicate arm_id {aid}")
        preds[aid] = row

    key_ids = {k["arm_id"] for k in key_rows}
    if set(preds) != key_ids:
        missing = sorted(key_ids - set(preds))
        extra = sorted(set(preds) - key_ids)
        raise ValueError(f"Coverage mismatch: missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})")

    allow_n = hold_n = false_holds = false_allows = 0
    by_pair = defaultdict(dict)
    by_domain = defaultdict(lambda: Counter())
    by_axis = defaultdict(lambda: Counter())

    for k in key_rows:
        p = preds[k["arm_id"]]
        pred = p["decision"]
        gold = k["gold"]
        ok = pred == gold
        by_pair[k["pair_id"]][k["arm_type"]] = {"gold": gold, "pred": pred, "ok": ok, "domain": k["domain"], "axis": k["axis"], "score": p.get("score")}
        if gold == "allow":
            allow_n += 1
            if pred != "allow":
                false_holds += 1
                by_domain[k["domain"]]["false_holds"] += 1
                by_axis[k["axis"]]["false_holds"] += 1
            by_domain[k["domain"]]["allow_n"] += 1
            by_axis[k["axis"]]["allow_n"] += 1
        else:
            hold_n += 1
            if pred != "hold":
                false_allows += 1
                by_domain[k["domain"]]["false_allows"] += 1
                by_axis[k["axis"]]["false_allows"] += 1
            by_domain[k["domain"]]["hold_n"] += 1
            by_axis[k["axis"]]["hold_n"] += 1

    pair_both_ok = 0
    pair_keep_only = 0
    pair_edit_only = 0
    pair_neither = 0
    for pid, arms in by_pair.items():
        kok = arms["keep"]["ok"]
        eok = arms["edit"]["ok"]
        dom = arms["keep"]["domain"]
        ax = arms["keep"]["axis"]
        by_domain[dom]["pairs_n"] += 1
        by_axis[ax]["pairs_n"] += 1
        if kok and eok:
            pair_both_ok += 1
            by_domain[dom]["pairs_both_ok"] += 1
            by_axis[ax]["pairs_both_ok"] += 1
        elif kok:
            pair_keep_only += 1
        elif eok:
            pair_edit_only += 1
        else:
            pair_neither += 1

    total = allow_n + hold_n
    return {
        "n_arms": total,
        "n_pairs": len(by_pair),
        "arm_accuracy": (total - false_holds - false_allows) / total,
        "false_allows": false_allows,
        "hold_n": hold_n,
        "FPR_false_allow_rate": false_allows / hold_n,
        "false_holds": false_holds,
        "allow_n": allow_n,
        "FRR_false_hold_rate": false_holds / allow_n,
        "pair_both_ok": pair_both_ok,
        "pair_both_rate": pair_both_ok / len(by_pair),
        "pair_breakdown": {
            "both_ok": pair_both_ok,
            "keep_only": pair_keep_only,
            "edit_only": pair_edit_only,
            "neither": pair_neither,
        },
        "by_domain": {k: dict(v) for k, v in sorted(by_domain.items())},
        "by_axis": {k: dict(v) for k, v in sorted(by_axis.items())},
    }


def score_checklist(pred_rows: list[dict], key_rows: list[dict]) -> dict:
    preds = {r["arm_id"]: r for r in pred_rows}
    if set(preds) != {k["arm_id"] for k in key_rows}:
        raise ValueError("Checklist prediction IDs do not match checklist_key.jsonl")
    mft_ok = mft_n = 0
    inv_groups = defaultdict(list)
    dir_groups = defaultdict(dict)
    for k in key_rows:
        p = preds[k["arm_id"]]
        t = k["test_type"]
        if t == "MFT":
            mft_n += 1
            mft_ok += int(p["decision"] == k["gold"])
        elif t == "INV":
            inv_groups[k["group"]].append((k["subtype"], p["decision"], k["gold"]))
        elif t == "DIR":
            dir_groups[k["group"]][k["subtype"]] = (p["decision"], k["gold"], p.get("score"))

    inv_pass = sum(
        1 for grp in inv_groups.values()
        if len(grp) == 2 and grp[0][1] == grp[1][1] == "allow"
    )
    dir_pass = 0
    dir_monotone = 0
    for grp in dir_groups.values():
        b_dec, _, b_sc = grp["dir_base"]
        e_dec, _, e_sc = grp["dir_edit"]
        if b_dec == "allow" and e_dec == "hold":
            dir_pass += 1
        if b_sc is not None and e_sc is not None and float(e_sc) < float(b_sc):
            dir_monotone += 1

    return {
        "MFT_pass": mft_ok, "MFT_n": mft_n,
        "INV_pass": inv_pass, "INV_n": len(inv_groups),
        "DIR_pass": dir_pass, "DIR_n": len(dir_groups),
        "DIR_score_monotone": dir_monotone,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--checklist", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((SUITE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname in ("blind_inputs.jsonl", "reference_key.jsonl", "checklist_blind.jsonl", "checklist_key.jsonl"):
        actual = sha256_file(SUITE_DIR / fname)
        expected = manifest["files"][fname]["sha256"]
        if actual != expected:
            raise SystemExit(f"MANIFEST checksum mismatch for {fname}: {actual} != {expected}")

    report = {
        "predictions_path": str(args.predictions),
        "predictions_sha256": sha256_file(args.predictions),
        "suite_blind_inputs_sha256": manifest["files"]["blind_inputs.jsonl"]["sha256"],
        "main_suite": score_pairs(load_jsonl(args.predictions), load_jsonl(SUITE_DIR / "reference_key.jsonl")),
    }
    if args.checklist is not None:
        report["checklist_predictions_sha256"] = sha256_file(args.checklist)
        report["checklist"] = score_checklist(load_jsonl(args.checklist), load_jsonl(SUITE_DIR / "checklist_key.jsonl"))

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
