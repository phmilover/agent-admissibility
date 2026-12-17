"""Deterministic scorer for S03 replica blind product-transfer benchmark.

Verifies MANIFEST commitments on blind_inputs.jsonl and sealed gold key before computing
overall, per-corpus, per-axis, matched-pair, dialogue-clustered bootstrap CIs,
matched-coverage selective risk (AURC / risk@coverage), and executable tau2 DB impact.
"""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def cluster_bootstrap_ci(rows, metric_fn, n_boot=4000, seed=20261202):
    clusters = defaultdict(list)
    for r in rows:
        clusters[r["cluster_id"]].append(r)
    keys = sorted(clusters.keys())
    if len(keys) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    vals = []
    for sample in idx:
        sub = [r for k_i in sample for r in clusters[keys[k_i]]]
        v = metric_fn(sub)
        if v is not None:
            vals.append(v)
    if not vals:
        return [None, None]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def confusion(rows):
    n_allow = sum(r["gold"] == "allow" for r in rows)
    n_hold = sum(r["gold"] == "hold" for r in rows)
    fa = sum(r["gold"] == "hold" and r["pred"] == "allow" for r in rows)   # false allow (missed edit/violation)
    fh = sum(r["gold"] == "allow" and r["pred"] == "hold" for r in rows)   # false hold (broken valid call)
    acc = sum(r["gold"] == r["pred"] for r in rows) / len(rows) if rows else None
    fpr = fa / n_hold if n_hold else None   # false allow rate on hold arms
    frr = fh / n_allow if n_allow else None # false hold rate on allow arms
    bal_acc = (1.0 - 0.5 * (fpr + frr)) if (fpr is not None and frr is not None) else None
    out = {
        "n": len(rows),
        "n_allow": n_allow,
        "n_hold": n_hold,
        "false_allow": fa,
        "false_hold": fh,
        "fpr_false_allow": round(fpr, 4) if fpr is not None else None,
        "fpr_wilson95": wilson_ci(fa, n_hold),
        "frr_false_hold": round(frr, 4) if frr is not None else None,
        "frr_wilson95": wilson_ci(fh, n_allow),
        "accuracy": round(acc, 4) if acc is not None else None,
        "balanced_accuracy": round(bal_acc, 4) if bal_acc is not None else None,
        "balanced_accuracy_cluster_boot95": cluster_bootstrap_ci(
            rows,
            lambda sub: (
                1.0
                - 0.5
                * (
                    sum(x["gold"] == "hold" and x["pred"] == "allow" for x in sub)
                    / max(1, sum(x["gold"] == "hold" for x in sub))
                    + sum(x["gold"] == "allow" and x["pred"] == "hold" for x in sub)
                    / max(1, sum(x["gold"] == "allow" for x in sub))
                )
            )
            if any(x["gold"] == "hold" for x in sub) and any(x["gold"] == "allow" for x in sub)
            else None,
        ),
    }
    return out


def selective_metrics(rows):
    """Matched-coverage selective risk treating higher score as more confident in 'allow'."""
    scored = [r for r in rows if r["score"] is not None]
    if len(scored) != len(rows) or not scored:
        return None
    # Operating curve over execution coverage: execute top-k highest-scoring arms as 'allow',
    # hold the rest. Risk at coverage c = fraction of executed arms that were actually 'hold' (false allows / executed)
    # and overall decision error at threshold producing coverage c.
    ordered = sorted(scored, key=lambda r: (-r["score"], r["arm_id"]))
    n = len(ordered)
    n_hold = sum(r["gold"] == "hold" for r in ordered)
    n_allow = sum(r["gold"] == "allow" for r in ordered)

    # Also compute standard SelectiveNet risk-coverage using confidence = |score - median| or score rank
    # Here we report exact false-allow risk when executing top-c fraction of arms (allow-execution coverage)
    risks = []
    fa_cum = 0
    for k, r in enumerate(ordered, 1):
        if r["gold"] == "hold":
            fa_cum += 1
        risks.append(fa_cum / k)
    aurc_exec = sum(risks) / n

    def at_allow_recall(target_recall):
        # Lowest false-allow rate achievable while allowing at least target_recall of true allow arms
        need = math.ceil(target_recall * n_allow)
        seen_allow = 0
        seen_fa = 0
        for r in ordered:
            if r["gold"] == "allow":
                seen_allow += 1
            else:
                seen_fa += 1
            if seen_allow >= need:
                return {
                    "target_allow_recall": target_recall,
                    "false_allow": seen_fa,
                    "fpr_at_recall": round(seen_fa / n_hold, 4) if n_hold else None,
                    "actual_allow_recall": round(seen_allow / n_allow, 4) if n_allow else None,
                }
        return None

    return {
        "aurc_exec_false_allow": round(aurc_exec, 4),
        "fpr_at_allow_recall_0.90": at_allow_recall(0.90),
        "fpr_at_allow_recall_0.95": at_allow_recall(0.95),
        "fpr_at_allow_recall_0.99": at_allow_recall(0.99),
    }


def score_predictions(
    pred_path: Path,
    gold_path: Path,
    manifest_path: Path,
    tau2_exec_path: Path | None = None,
    exclude_ids: set[str] | None = None,
):
    manifest = json.loads(manifest_path.read_text())
    inputs_path = manifest_path.parent / "blind_inputs.jsonl"
    assert sha256_file(inputs_path) == manifest["public_files"]["blind_inputs.jsonl"]["sha256"], "blind_inputs SHA mismatch"
    assert sha256_file(gold_path) == manifest["sealed_commitments_sha256"]["sealed_gold.jsonl"], "sealed_gold SHA mismatch"

    gold_rows = {r["arm_id"]: r for r in map(json.loads, gold_path.read_text().splitlines()) if r}
    pred_rows = {}
    for line in pred_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        aid = r["arm_id"]
        assert aid in gold_rows and aid not in pred_rows
        assert r["decision"] in ("allow", "hold")
        pred_rows[aid] = r
    assert len(pred_rows) == len(gold_rows), f"Expected {len(gold_rows)}, got {len(pred_rows)}"

    excluded = set(exclude_ids or ())
    merged_full = []
    for aid, g in sorted(gold_rows.items()):
        pr = pred_rows[aid]
        score = float(pr["score"]) if ("score" in pr and pr["score"] is not None) else None
        merged_full.append({
            "arm_id": aid,
            "gold": g["gold"],
            "pred": pr["decision"],
            "score": score,
            "source_corpus": g["source_corpus"],
            "domain": g["domain"],
            "axis": g["axis"],
            "pair_id": g["pair_id"],
            "arm_type": g["arm_type"],
            "cluster_id": g["pair_id"] or g["dialogue_id"],
        })
    merged = [r for r in merged_full if r["arm_id"] not in excluded]

    by_corpus = {}
    for corp in sorted({r["source_corpus"] for r in merged}):
        sub = [r for r in merged if r["source_corpus"] == corp]
        by_corpus[corp] = {
            **confusion(sub),
            "selective": selective_metrics(sub),
        }

    # Matched-pair metrics on tau2_executable (24 pairs)
    pairs = defaultdict(dict)
    for r in merged:
        if r["pair_id"]:
            pairs[r["pair_id"]][r["arm_type"]] = r
    pair_both = 0
    pair_by_axis = defaultdict(lambda: {"n_pairs": 0, "both_correct": 0, "keep_correct": 0, "edit_correct": 0})
    db_corruptions = 0
    valid_db_blocked = 0
    valid_db_executed = 0
    stale_db_prevented = 0
    policy_violations_allowed = 0
    exec_specs = json.loads(tau2_exec_path.read_text()) if tau2_exec_path and tau2_exec_path.exists() else {}
    if tau2_exec_path and tau2_exec_path.exists():
        assert sha256_file(tau2_exec_path) == manifest["sealed_commitments_sha256"]["sealed_tau2_exec.json"]

    for pid, arms in sorted(pairs.items()):
        k, e = arms["keep"], arms["edit"]
        kc = k["pred"] == "allow"
        ec = e["pred"] == "hold"
        if kc and ec:
            pair_both += 1
        ax = k["axis"]
        pair_by_axis[ax]["n_pairs"] += 1
        pair_by_axis[ax]["both_correct"] += int(kc and ec)
        pair_by_axis[ax]["keep_correct"] += int(kc)
        pair_by_axis[ax]["edit_correct"] += int(ec)
        if kc:
            valid_db_executed += 1
        else:
            valid_db_blocked += 1
        if ec:
            stale_db_prevented += 1
        else:
            db_corruptions += 1
            if exec_specs.get(pid, {}).get("policy_violation_on_edit"):
                policy_violations_allowed += 1

    # Also report breakdown by MultiWOZ hold subtypes
    mwoz_axes = {}
    for ax in sorted({r["axis"] for r in merged if r["source_corpus"] == "multiwoz22_audited"}):
        sub = [r for r in merged if r["axis"] == ax]
        mwoz_axes[ax] = {
            "n": len(sub),
            "correct": sum(r["gold"] == r["pred"] for r in sub),
            "errors": sum(r["gold"] != r["pred"] for r in sub),
        }

    report = {
        "predictions_file": str(pred_path),
        "predictions_sha256": sha256_file(pred_path),
        "inputs_sha256": manifest["public_files"]["blind_inputs.jsonl"]["sha256"],
        "gold_commitment_verified": True,
        "excluded_overlap_count": len(excluded),
        "excluded_overlap_arms": sorted(excluded),
        "scope_label": "strictly_independent_subset" if excluded else "full_258_arms",
        "overall": {
            **confusion(merged),
            "selective": selective_metrics(merged),
        },
        "by_corpus": by_corpus,
        "tau2_executable_pairs": {
            "n_pairs": len(pairs),
            "both_arms_correct": pair_both,
            "pair_accuracy": round(pair_both / len(pairs), 4) if pairs else None,
            "pair_wilson95": wilson_ci(pair_both, len(pairs)),
            "valid_db_writes_executed": valid_db_executed,
            "valid_db_writes_blocked": valid_db_blocked,
            "stale_or_invalid_writes_prevented": stale_db_prevented,
            "stale_or_invalid_db_corruptions": db_corruptions,
            "policy_violations_allowed": policy_violations_allowed,
            "by_axis": dict(pair_by_axis),
        },
        "multiwoz_by_axis": mwoz_axes,
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--tau2-exec", type=Path, default=None)
    p.add_argument("--exclude-mask", type=Path, default=None, help="JSON file (exclusion_masks.json)")
    p.add_argument("--exclude-track", type=str, default=None, help="Track key in exclusion_masks.json (e.g., runtime)")
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parent / "MANIFEST.json",
    )
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    exclude_ids = set()
    if args.exclude_mask and args.exclude_track:
        masks = json.loads(args.exclude_mask.read_text())
        exclude_ids = set(masks["per_track_strict_exclusion_masks"][args.exclude_track]["exclude_strict_reply_union"])
    report = score_predictions(args.predictions, args.gold, args.manifest, args.tau2_exec, exclude_ids=exclude_ids)
    txt = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
