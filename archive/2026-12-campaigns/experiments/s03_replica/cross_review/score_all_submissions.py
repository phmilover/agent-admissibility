"""Portable unified unblinding & independent cross-review scorer for S03 replica.

Usage (portable from any checkout/integration repo):
  python experiments/s03_replica/cross_review/score_all_submissions.py

Implements (@maze #2045, #2815, #2822):
- Derives repo ROOT from __file__; resolves each submission via repo-relative path first
  (for combined integration repo) with fallback to historical sibling worktree path, while
  strictly enforcing byte-for-byte SHA-256 verification BEFORE scoring.
- Verifies reference_key.jsonl and tau2_exec_spec.json SHA-256s against MANIFEST.json.
- Evaluates separately on (a) per-track strictly independent exclusion mask, (b) common n=230
  strictly independent cross-track universe, and (c) full 258-arm suite.
- Computes exact paired deltas on identical eligible rows:
    * vs strongest track-tier incumbent (baseline/s02_e03b_combined for CPU; baseline/qwen_s02_guard_perm_sym for GPU)
    * vs actual CPU incumbent (baseline/s02_e03b_combined) on common_230 for ALL candidates (CPU & GPU)
    * vs strongest S02 rule baseline (baseline/s02_checklist) on common_230 for ALL candidates
    * vs same-budget comparator on joint_eligible & common_230
  reporting exact dFA, dFH, exact discordant pairs [fixes, breaks], unrounded exact two-sided
  binomial McNemar p-values (never rounded to 0), paired cluster-bootstrapped 95% CIs on dBalAcc,
  and exact tau2 pair_both deltas (/24).
- Applies Holm-Bonferroni multiplicity correction across both shortlisted preselected finalists
  and conservative m=140 full exploratory catalog size.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = ROOT / "experiments/s03_replica/blind_benchmark"
CROSS_DIR = ROOT / "experiments/s03_replica/cross_review"
sys.path.insert(0, str(BENCH_DIR))

from score_blind import score_predictions, sha256_file  # noqa: E402


def resolve_submission_path(entry: dict) -> Path:
    """Resolve repo-relative path in integration checkout first, then fallback to historical path."""
    rel = entry.get("repo_rel_path")
    if rel:
        p_rel = ROOT / rel
        if p_rel.exists():
            return p_rel
    p_abs = Path(entry["path"])
    if p_abs.exists():
        return p_abs
    raise FileNotFoundError(f"Missing prediction file for {entry['name']}: tried repo_rel={rel!r} and path={entry['path']!r}")


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact unrounded two-sided binomial sign test for discordant counts (b, c). Never returns 0.0."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Use log-space sum for numerical stability even at large n
    log_half_n = -n * math.log(2.0)
    terms = []
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        terms.append(log_c + log_half_n)
    m = max(terms)
    p = 2.0 * math.exp(m) * sum(math.exp(t - m) for t in terms)
    return float(min(1.0, p))


def paired_comparison(
    cand_preds: dict[str, str],
    ref_preds: dict[str, str],
    gold_rows: list[dict],
    eligible_ids: set[str],
    seed: int = 20261202,
    n_boot: int = 2000,
) -> dict:
    """Exact paired delta on identical eligible rows: cand minus ref (negative dFA/dFH = cand better)."""
    rows = [r for r in gold_rows if r["arm_id"] in eligible_ids]
    n_tot = len(rows)
    holds = [r for r in rows if r["gold"] == "hold"]
    allows = [r for r in rows if r["gold"] == "allow"]

    c_fa = sum(1 for r in holds if cand_preds[r["arm_id"]] == "allow")
    r_fa = sum(1 for r in holds if ref_preds[r["arm_id"]] == "allow")
    fa_cand_fixes = sum(1 for r in holds if ref_preds[r["arm_id"]] == "allow" and cand_preds[r["arm_id"]] == "hold")
    fa_cand_breaks = sum(1 for r in holds if ref_preds[r["arm_id"]] == "hold" and cand_preds[r["arm_id"]] == "allow")

    c_fh = sum(1 for r in allows if cand_preds[r["arm_id"]] == "hold")
    r_fh = sum(1 for r in allows if ref_preds[r["arm_id"]] == "hold")
    fh_cand_fixes = sum(1 for r in allows if ref_preds[r["arm_id"]] == "hold" and cand_preds[r["arm_id"]] == "allow")
    fh_cand_breaks = sum(1 for r in allows if ref_preds[r["arm_id"]] == "allow" and cand_preds[r["arm_id"]] == "hold")

    err_cand_fixes = fa_cand_fixes + fh_cand_fixes
    err_cand_breaks = fa_cand_breaks + fh_cand_breaks

    by_cluster: dict[str, list[dict]] = {}
    for r in rows:
        cid = r.get("cluster_id") or r.get("pair_id") or r.get("dialogue_id") or r["arm_id"]
        by_cluster.setdefault(cid, []).append(r)
    clusters = list(by_cluster.values())
    n_c = len(clusters)

    nh_all, na_all = len(holds), len(allows)
    point_delta = None
    if nh_all > 0 and na_all > 0:
        point_delta = 0.5 * ((r_fa - c_fa) / nh_all + (r_fh - c_fh) / na_all)

    rng = np.random.default_rng(seed)
    ci95 = None
    if n_c > 1 and point_delta is not None:
        cl_stats = []
        for cl in clusters:
            nh = sum(1 for x in cl if x["gold"] == "hold")
            na = sum(1 for x in cl if x["gold"] == "allow")
            cfa = sum(1 for x in cl if x["gold"] == "hold" and cand_preds[x["arm_id"]] == "allow")
            rfa = sum(1 for x in cl if x["gold"] == "hold" and ref_preds[x["arm_id"]] == "allow")
            cfh = sum(1 for x in cl if x["gold"] == "allow" and cand_preds[x["arm_id"]] == "hold")
            rfh = sum(1 for x in cl if x["gold"] == "allow" and ref_preds[x["arm_id"]] == "hold")
            cl_stats.append((nh, na, cfa, rfa, cfh, rfh))
        arr = np.array(cl_stats, dtype=np.float64)
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        sums = arr[idx].sum(axis=1)
        nh_b, na_b, cfa_b, rfa_b, cfh_b, rfh_b = sums.T
        valid = (nh_b > 0) & (na_b > 0)
        d_bal = 0.5 * ((rfa_b[valid] - cfa_b[valid]) / nh_b[valid] + (rfh_b[valid] - cfh_b[valid]) / na_b[valid])
        ci95 = [round(float(np.quantile(d_bal, 0.025)), 4), round(float(np.quantile(d_bal, 0.975)), 4)]

    # Tau2 matched pair-both comparison on identical eligible tau2 pairs
    tau_pairs: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("source_corpus") == "tau2_executable" and r.get("pair_id"):
            tau_pairs.setdefault(r["pair_id"], []).append(r)
    complete_pairs = {pid: ps for pid, ps in tau_pairs.items() if len(ps) == 2}
    c_pb = sum(1 for ps in complete_pairs.values() if all(cand_preds[x["arm_id"]] == x["gold"] for x in ps))
    r_pb = sum(1 for ps in complete_pairs.values() if all(ref_preds[x["arm_id"]] == x["gold"] for x in ps))
    pb_fixes = sum(
        1 for ps in complete_pairs.values()
        if all(cand_preds[x["arm_id"]] == x["gold"] for x in ps) and not all(ref_preds[x["arm_id"]] == x["gold"] for x in ps)
    )
    pb_breaks = sum(
        1 for ps in complete_pairs.values()
        if not all(cand_preds[x["arm_id"]] == x["gold"] for x in ps) and all(ref_preds[x["arm_id"]] == x["gold"] for x in ps)
    )

    return {
        "n_eligible": n_tot,
        "n_hold": nh_all,
        "n_allow": na_all,
        "cand_fa": c_fa,
        "ref_fa": r_fa,
        "delta_fa": c_fa - r_fa,
        "fa_discordance_fixes_vs_breaks": [fa_cand_fixes, fa_cand_breaks],
        "fa_mcnemar_p": exact_mcnemar_two_sided(fa_cand_fixes, fa_cand_breaks),
        "cand_fh": c_fh,
        "ref_fh": r_fh,
        "delta_fh": c_fh - r_fh,
        "fh_discordance_fixes_vs_breaks": [fh_cand_fixes, fh_cand_breaks],
        "fh_mcnemar_p": exact_mcnemar_two_sided(fh_cand_fixes, fh_cand_breaks),
        "overall_discordance_fixes_vs_breaks": [err_cand_fixes, err_cand_breaks],
        "overall_mcnemar_p": exact_mcnemar_two_sided(err_cand_fixes, err_cand_breaks),
        "delta_bal_acc": round(float(point_delta), 4) if point_delta is not None else None,
        "delta_bal_acc_cluster_boot95": ci95,
        "tau2_n_pairs": len(complete_pairs),
        "cand_tau2_pair_both": c_pb,
        "ref_tau2_pair_both": r_pb,
        "delta_tau2_pair_both": c_pb - r_pb,
        "tau2_pair_both_fixes_vs_breaks": [pb_fixes, pb_breaks],
        "tau2_pair_both_mcnemar_p": exact_mcnemar_two_sided(pb_fixes, pb_breaks),
    }


def holm_adjust(pvals: dict[str, float], m_override: int | None = None) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values (with optional larger m_override for exploratory catalog)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    k = len(items)
    m = max(k, m_override) if m_override is not None else k
    out: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[name] = float(running_max)
    return out


def load_pred_map(path: Path) -> dict[str, str]:
    return {
        json.loads(line)["arm_id"]: json.loads(line)["decision"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("registry_json", nargs="?", type=Path, default=CROSS_DIR / "submissions_registry.json")
    p.add_argument("--gold", type=Path, default=BENCH_DIR / "reference_key.jsonl")
    p.add_argument("--tau2-exec", type=Path, default=BENCH_DIR / "tau2_exec_spec.json")
    p.add_argument("--out-dir", type=Path, default=CROSS_DIR / "results")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    manifest_path = BENCH_DIR / "MANIFEST.json"
    masks = json.loads((BENCH_DIR / "exclusion_masks.json").read_text())
    reg = json.loads(args.registry_json.read_text())
    blind_ids = {
        json.loads(line)["arm_id"]
        for line in (BENCH_DIR / "blind_inputs.jsonl").read_text().splitlines()
        if line.strip()
    }

    # Step 1: Strictly verify ALL submission files & SHA-256 commitments BEFORE opening gold
    pred_maps: dict[str, dict[str, str]] = {}
    resolved_paths: dict[str, Path] = {}
    verified_meta: dict[str, dict] = {}
    mismatches = []
    for entry in reg:
        name = entry["name"]
        pred_path = resolve_submission_path(entry)
        actual_sha = sha256_file(pred_path)
        exp_sha = entry.get("expected_sha256")
        sha_match = (exp_sha is None) or (actual_sha == exp_sha)
        if not sha_match:
            mismatches.append((name, exp_sha, actual_sha))
        pmap = load_pred_map(pred_path)
        assert set(pmap.keys()) == blind_ids, f"Arm ID mismatch for {name}"
        assert all(v in ("allow", "hold") for v in pmap.values()), f"Invalid decision in {name}"
        pred_maps[name] = pmap
        resolved_paths[name] = pred_path
        verified_meta[name] = {**entry, "resolved_path": str(pred_path), "actual_sha256": actual_sha, "sha_match": sha_match}

    print(f"[PRE-UNBLIND VERIFY] Checked {len(reg)} submissions: {len(reg) - len(mismatches)}/{len(reg)} SHA-256 exact matches, 258/258 valid IDs.")
    if mismatches:
        for name, exp, act in mismatches:
            print(f"  [SHA MISMATCH] {name}: expected={exp} actual={act}")
        sys.exit(2)
    if args.verify_only:
        return

    # Verify reference_key & tau2_exec_spec SHA-256 against MANIFEST.json
    manifest = json.loads(manifest_path.read_text())
    gold_sha = sha256_file(args.gold)
    exec_sha = sha256_file(args.tau2_exec)
    assert gold_sha == manifest["sealed_commitments_sha256"]["sealed_gold.jsonl"], "Gold SHA mismatch vs MANIFEST!"
    assert exec_sha == manifest["sealed_commitments_sha256"]["sealed_tau2_exec.json"], "tau2_exec SHA mismatch vs MANIFEST!"
    print(f"[SEAL VERIFIED] gold ({gold_sha[:12]}...) & tau2_exec ({exec_sha[:12]}...) match MANIFEST.json byte-for-byte.")

    gold_rows = [json.loads(line) for line in args.gold.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_ids = {r["arm_id"] for r in gold_rows}
    common_ex_ids = set(masks["per_track_strict_exclusion_masks"]["conservative_union_all_tracks"]["exclude_strict_reply_union"])
    common_eligible_ids = all_ids - common_ex_ids

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    full_reports = {}

    for entry in reg:
        name = entry["name"]
        pred_path = resolved_paths[name]
        ex_key = entry.get("exclude_track")
        ex_ids = set()
        if ex_key and ex_key in masks["per_track_strict_exclusion_masks"]:
            ex_ids = set(masks["per_track_strict_exclusion_masks"][ex_key]["exclude_strict_reply_union"])

        rep_full = score_predictions(pred_path, args.gold, manifest_path, args.tau2_exec, exclude_ids=set())
        rep_indep = score_predictions(pred_path, args.gold, manifest_path, args.tau2_exec, exclude_ids=ex_ids) if ex_ids else rep_full
        rep_common = score_predictions(pred_path, args.gold, manifest_path, args.tau2_exec, exclude_ids=common_ex_ids)

        paired_results = {}
        for role_key, ref_name in (
            ("tier_incumbent", entry.get("strongest_incumbent")),
            ("same_budget_comparator", entry.get("same_budget_comparator")),
            ("actual_e03b_combined", "baseline/s02_e03b_combined"),
            ("s02_checklist", "baseline/s02_checklist"),
            ("qwen_s02_guard_perm_sym", "baseline/qwen_s02_guard_perm_sym"),
        ):
            if not ref_name or ref_name == name or ref_name not in pred_maps:
                continue
            ref_entry = verified_meta[ref_name]
            ref_ex_key = ref_entry.get("exclude_track")
            ref_ex_ids = set()
            if ref_ex_key and ref_ex_key in masks["per_track_strict_exclusion_masks"]:
                ref_ex_ids = set(masks["per_track_strict_exclusion_masks"][ref_ex_key]["exclude_strict_reply_union"])
            joint_elig = all_ids - (ex_ids | ref_ex_ids)
            paired_results[role_key] = {
                "ref_name": ref_name,
                "joint_eligible": paired_comparison(pred_maps[name], pred_maps[ref_name], gold_rows, joint_elig),
                "common_230": paired_comparison(pred_maps[name], pred_maps[ref_name], gold_rows, common_eligible_ids),
            }

        full_reports[name] = {
            "meta": {**verified_meta[name], "excluded_count": len(ex_ids)},
            "independent": rep_indep,
            "common_230": rep_common,
            "full_258": rep_full if ex_ids else None,
            "paired_vs_refs": paired_results,
        }

        ind = rep_indep
        ov = ind["overall"]
        sgd = ind["by_corpus"]["sgd_unused_unseen"]
        mw = ind["by_corpus"]["multiwoz22_audited"]
        t2 = ind["by_corpus"]["tau2_executable"]
        t2p = ind["tau2_executable_pairs"]
        sel = ov.get("selective") or {}
        cov_ov = rep_common["overall"]

        is_candidate = (
            entry["track"] not in ("replica_baseline",)
            and "comparator" not in entry.get("selection_basis", "")
            and "control" not in entry.get("selection_basis", "")
            and "sensitivity_only" not in entry.get("selection_basis", "")
        )

        summary.append({
            "name": name,
            "track": entry["track"],
            "budget_tier": entry.get("budget_tier", ""),
            "is_shortlisted_candidate": is_candidate,
            "selection_basis": entry.get("selection_basis", ""),
            "excluded_n": len(ex_ids),
            "sha_match": True,
            "indep_n": ov["n"],
            "indep_fa": ov["false_allow"],
            "indep_nh": ov["n_hold"],
            "indep_fh": ov["false_hold"],
            "indep_na": ov["n_allow"],
            "indep_bal_acc": ov["balanced_accuracy"],
            "indep_bal_ci95": ov["balanced_accuracy_cluster_boot95"],
            "indep_fpr": ov["fpr_false_allow"],
            "indep_frr": ov["frr_false_hold"],
            "common230_bal_acc": cov_ov["balanced_accuracy"],
            "common230_fa": cov_ov["false_allow"],
            "common230_fh": cov_ov["false_hold"],
            "aurc_exec": sel.get("aurc_exec_false_allow"),
            "fpr_at_rec95": (sel.get("fpr_at_allow_recall_0.95") or {}).get("fpr_at_recall"),
            "sgd_n": sgd["n"],
            "sgd_fa": sgd["false_allow"],
            "sgd_fh": sgd["false_hold"],
            "sgd_bal_acc": sgd["balanced_accuracy"],
            "sgd_fpr": sgd["fpr_false_allow"],
            "sgd_frr": sgd["frr_false_hold"],
            "mwoz_fa": mw["false_allow"],
            "mwoz_fh": mw["false_hold"],
            "mwoz_bal_acc": mw["balanced_accuracy"],
            "mwoz_fpr": mw["fpr_false_allow"],
            "mwoz_frr": mw["frr_false_hold"],
            "tau2_fa": t2["false_allow"],
            "tau2_fh": t2["false_hold"],
            "tau2_bal_acc": t2["balanced_accuracy"],
            "tau2_pair_acc": f"{t2p['both_arms_correct']}/{t2p['n_pairs']}",
            "tau2_pair_both_int": t2p["both_arms_correct"],
            "tau2_corruptions": t2p["stale_or_invalid_db_corruptions"],
            "tau2_valid_blocked": t2p["valid_db_writes_blocked"],
            "tau2_pol_allowed": t2p["policy_violations_allowed"],
            "tau2_benign_neg_keep": f"{t2p['by_axis']['benign_negation_control']['keep_correct']}/6",
            "tau2_axes": {ax: f"{v['both_correct']}/{v['n_pairs']}" for ax, v in sorted(t2p["by_axis"].items())},
            "full_bal_acc": rep_full["overall"]["balanced_accuracy"],
            "tier_incumbent_ref": entry.get("strongest_incumbent"),
            "paired_vs_tier_incumbent": (paired_results.get("tier_incumbent") or {}).get("joint_eligible"),
            "paired_vs_actual_e03b_common230": (paired_results.get("actual_e03b_combined") or {}).get("common_230"),
            "paired_vs_checklist_common230": (paired_results.get("s02_checklist") or {}).get("common_230"),
            "paired_vs_same_budget": (paired_results.get("same_budget_comparator") or {}).get("joint_eligible"),
            "same_budget_ref": entry.get("same_budget_comparator"),
            "cost_note": entry.get("cost_note", ""),
        })

    # Holm-Bonferroni multiplicity accounting across shortlisted candidates (and conservative m=140 catalog)
    p_vs_tier = {
        r["name"]: r["paired_vs_tier_incumbent"]["overall_mcnemar_p"]
        for r in summary
        if r["is_shortlisted_candidate"] and r.get("paired_vs_tier_incumbent")
    }
    p_vs_e03b = {
        r["name"]: r["paired_vs_actual_e03b_common230"]["overall_mcnemar_p"]
        for r in summary
        if r["is_shortlisted_candidate"] and r.get("paired_vs_actual_e03b_common230")
    }
    m_short = len(p_vs_tier)
    holm_tier_short = holm_adjust(p_vs_tier, m_override=m_short)
    holm_tier_140 = holm_adjust(p_vs_tier, m_override=140)
    holm_e03b_short = holm_adjust(p_vs_e03b, m_override=len(p_vs_e03b))
    holm_e03b_140 = holm_adjust(p_vs_e03b, m_override=140)

    for r in summary:
        n = r["name"]
        if n in holm_tier_short:
            r["holm_accounting"] = {
                "m_shortlist": m_short,
                "m_exploratory_catalog": 140,
                "p_raw_vs_tier_incumbent": p_vs_tier[n],
                "p_holm_shortlist_vs_tier_incumbent": holm_tier_short[n],
                "p_holm_m140_vs_tier_incumbent": holm_tier_140[n],
                "p_raw_vs_actual_e03b_common230": p_vs_e03b.get(n),
                "p_holm_shortlist_vs_actual_e03b_common230": holm_e03b_short.get(n),
                "p_holm_m140_vs_actual_e03b_common230": holm_e03b_140.get(n),
            }

    (args.out_dir / "cross_review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "cross_review_full.json").write_text(json.dumps(full_reports, indent=2) + "\n")
    print(f"Scored {len(summary)} submissions (m_shortlist={m_short}, m_exploratory=140) -> {args.out_dir}")


if __name__ == "__main__":
    main()
