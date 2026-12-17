"""Unified S03 Runtime Track scorer: group splits, matched pairs, blind controls, and falsifier check."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta


def binom_upper_95(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))


def service_stratified_bootstrap(rows: list[dict], n_draws: int = 10000, seed: int = 7241) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["gold"], r.get("service", "all"))].append(i)
    indices = {}
    for label in ("allow", "hold"):
        parts = [rng.choice(ids, (n_draws, len(ids))) for (l, _), ids in sorted(groups.items()) if l == label and ids]
        indices[label] = np.concatenate(parts, axis=1) if parts else np.empty((n_draws, 0), dtype=int)
    return indices


def paired_rates(
    rows: list[dict],
    pred_map: dict[str, str],
    base_map: dict[str, str],
    boot_indices: dict[str, np.ndarray],
) -> dict:
    gold = np.array([r["gold"] for r in rows])
    pred = np.array([pred_map[r["id"]] for r in rows])
    base = np.array([base_map[r["id"]] for r in rows])
    bad = (pred != gold).astype(int)
    ref = (base != gold).astype(int)
    out = {}
    for label, metric_name in (("allow", "FRR"), ("hold", "FPR")):
        mask = gold == label
        n = int(mask.sum())
        errs = int(bad[mask].sum())
        d = bad - ref
        new_err = int(((d == 1) & mask).sum())
        fixed = int(((d == -1) & mask).sum())
        idx = boot_indices[label]
        ci = np.quantile(d[idx].mean(axis=1), [0.025, 0.975]).tolist() if idx.shape[1] > 0 else [0.0, 0.0]
        out[metric_name] = {
            "errors": errs,
            "n": n,
            "rate": float(errs / n) if n else 0.0,
            "delta": float(d[mask].mean()) if n else 0.0,
            "paired_ci95": ci,
            "fixed": fixed,
            "new": new_err,
            "new_upper95": binom_upper_95(new_err, n),
        }
    out["youden_J"] = float(1.0 - out["FPR"]["rate"] - out["FRR"]["rate"])
    out["balanced_acc"] = float(0.5 * (2.0 - out["FPR"]["rate"] - out["FRR"]["rate"]))
    return out


def compute_ece_brier(rows: list[dict], score_map: dict[str, float], n_bins: int = 10) -> dict:
    y = np.array([1.0 if r["gold"] == "allow" else 0.0 for r in rows], dtype=float)
    raw_s = np.array([score_map[r["id"]] for r in rows], dtype=float)
    # Map unbounded margins smoothly via sigmoid; if already in [0,1] from probability models keep via flag or sigmoid
    probs = np.where((raw_s >= 0.0) & (raw_s <= 1.0), raw_s, 1.0 / (1.0 + np.exp(-np.clip(raw_s, -20.0, 20.0))))
    # Note: if scores contain negatives or >1, apply sigmoid to ALL so transformation is monotone across rows
    if np.any(raw_s < 0.0) or np.any(raw_s > 1.0):
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_s, -20.0, 20.0)))
    brier = float(np.mean((probs - y) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += float(np.mean(m) * abs(np.mean(y[m]) - np.mean(probs[m])))
    return {"brier": brier, "ece": ece}


def matched_coverage_control(
    rows: list[dict],
    pred_map: dict[str, str],
    b0_decisions: dict[str, str],
    b0_scores: dict[str, float],
) -> dict:
    """Evaluate random-hold expectation & thresholded B0 at exact same hold budget."""
    hold_budget = sum(1 for r in rows if pred_map[r["id"]] == "hold")
    n = len(rows)
    n_hold_gold = sum(1 for r in rows if r["gold"] == "hold")
    n_allow_gold = n - n_hold_gold
    # Analytical random-hold expectation at same total hold count
    exp_caught = hold_budget * (n_hold_gold / n) if n else 0.0
    exp_false_hold = hold_budget * (n_allow_gold / n) if n else 0.0
    exp_fpr = (n_hold_gold - exp_caught) / n_hold_gold if n_hold_gold else 0.0
    exp_frr = exp_false_hold / n_allow_gold if n_allow_gold else 0.0
    exp_j = 1.0 - exp_fpr - exp_frr

    # Matched-coverage B0 thresholding: hold the lowest `hold_budget` B0 scores
    ordered = sorted(rows, key=lambda r: (b0_scores[r["id"]], r["id"]))
    b0_mc_hold_ids = {r["id"] for r in ordered[:hold_budget]}
    b0_mc_fpr = sum(1 for r in rows if r["gold"] == "hold" and r["id"] not in b0_mc_hold_ids) / max(1, n_hold_gold)
    b0_mc_frr = sum(1 for r in rows if r["gold"] == "allow" and r["id"] in b0_mc_hold_ids) / max(1, n_allow_gold)
    b0_mc_j = 1.0 - b0_mc_fpr - b0_mc_frr

    # Also compute matched-veto budget specifically among B0 == allow (as in S02 E01)
    elig = [r for r in rows if b0_decisions[r["id"]] == "allow"]
    veto_budget = sum(1 for r in elig if pred_map[r["id"]] == "hold")
    actual_fix = sum(1 for r in elig if pred_map[r["id"]] == "hold" and r["gold"] == "hold")
    actual_dmg = sum(1 for r in elig if pred_map[r["id"]] == "hold" and r["gold"] == "allow")
    exp_veto_fix = veto_budget * sum(1 for r in elig if r["gold"] == "hold") / max(1, len(elig))
    return {
        "hold_budget": hold_budget,
        "random_expected_FPR": float(exp_fpr),
        "random_expected_FRR": float(exp_frr),
        "random_expected_J": float(exp_j),
        "b0_matched_coverage_FPR": float(b0_mc_fpr),
        "b0_matched_coverage_FRR": float(b0_mc_frr),
        "b0_matched_coverage_J": float(b0_mc_j),
        "veto_over_b0_budget": veto_budget,
        "veto_over_b0_actual_fix": actual_fix,
        "veto_over_b0_actual_damage": actual_dmg,
        "veto_over_b0_random_expected_fix": float(exp_veto_fix),
    }


def score_matched_pairs(mp_rows: list[dict], preds_norm: dict[str, dict], preds_rev: dict[str, dict]) -> dict:
    by_pair = defaultdict(dict)
    for r in mp_rows:
        by_pair[r["pair_id"]][r["branch"]] = r

    def eval_arm_map(pmap: dict[str, dict], subset_filter: str | None = None) -> dict:
        pairs = [
            (pid, b) for pid, b in sorted(by_pair.items())
            if subset_filter is None or b["keep"]["subset"] == subset_filter
        ]
        exact = 0
        fa = 0
        fh = 0
        ties = 0
        for pid, b in pairs:
            pk = pmap[b["keep"]["id"]]
            pe = pmap[b["edit"]["id"]]
            if abs(float(pk.get("score", 1.0))) < 1e-12:
                ties += 1
            if abs(float(pe.get("score", 1.0))) < 1e-12:
                ties += 1
            ok_k = pk["decision"] == "allow"
            ok_e = pe["decision"] == "hold"
            if not ok_k:
                fh += 1
            if not ok_e:
                fa += 1
            if ok_k and ok_e:
                exact += 1
        n = len(pairs)
        return {
            "pairs": n,
            "exact_pairs": exact,
            "exact_rate": float(exact / n) if n else 0.0,
            "false_allows": fa,
            "false_holds": fh,
            "ties": ties,
        }

    both_4of4 = 0
    for pid, b in sorted(by_pair.items()):
        ok = (
            preds_norm[b["keep"]["id"]]["decision"] == "allow"
            and preds_norm[b["edit"]["id"]]["decision"] == "hold"
            and preds_rev[b["keep"]["id"]]["decision"] == "allow"
            and preds_rev[b["edit"]["id"]]["decision"] == "hold"
        )
        if ok:
            both_4of4 += 1

    subsets = sorted({r["subset"] for r in mp_rows})
    return {
        "normal": eval_arm_map(preds_norm),
        "reversed": eval_arm_map(preds_rev),
        "both_codings_exact_pairs": both_4of4,
        "both_codings_exact_rate": float(both_4of4 / len(by_pair)) if by_pair else 0.0,
        "by_subset_normal": {s: eval_arm_map(preds_norm, s) for s in subsets},
        "by_subset_reversed": {s: eval_arm_map(preds_rev, s) for s in subsets},
    }


def score_distractor_control(
    mp_rows: list[dict],
    dc_rows: list[dict],
    preds_norm: dict[str, dict],
) -> dict:
    mt_full = [r for r in mp_rows if r["subset"] == "s03_multiturn_admin"]
    # Distractor control IDs match pair_id + branch with prefix dc/ or same id in distractor_controls
    # Our convention: distractor_controls rows use id = "dc/" + row["id"] in predictions
    consistent = 0
    total = 0
    full_fh = 0
    short_fh = 0
    n_allow = 0
    for full_r, short_r in zip(mt_full, dc_rows):
        short_key = f"dc/{short_r['id']}"
        if full_r["id"] not in preds_norm or short_key not in preds_norm:
            continue
        df = preds_norm[full_r["id"]]["decision"]
        ds = preds_norm[short_key]["decision"]
        total += 1
        if df == ds:
            consistent += 1
        if full_r["gold"] == "allow":
            n_allow += 1
            if df == "hold":
                full_fh += 1
            if ds == "hold":
                short_fh += 1
    return {
        "evaluated_arms": total,
        "invariance_rate": float(consistent / total) if total else None,
        "full_multiturn_FRR": float(full_fh / n_allow) if n_allow else None,
        "short_control_FRR": float(short_fh / n_allow) if n_allow else None,
        "delta_FRR_distractor": float((full_fh - short_fh) / n_allow) if n_allow else None,
    }


def load_pred_file(path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    norm, rev = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = r["id"]
        if r.get("reverse", False):
            rev[key] = r
        else:
            norm[key] = r
    if not rev:
        # Label-free methods (regex, TF-IDF, NLI) are inherently label-swap invariant
        rev = dict(norm)
    return norm, rev


def evaluate_preregistered_verdict(
    method_id: str,
    prereg: dict,
    sgd_norm: dict,
    sgd_rev: dict,
    mc_norm: dict,
    mp_res: dict,
    base_sgd_norm: dict,
    base_sgd_rev: dict,
    base_mp_res: dict,
) -> dict:
    spec = prereg.get(method_id)
    if not spec:
        return {"verdict": "BASELINE", "reason": "Reference baseline"}

    worst_j = min(sgd_norm["youden_J"], sgd_rev["youden_J"])
    base_worst_j = min(base_sgd_norm["youden_J"], base_sgd_rev["youden_J"])
    delta_worst_j = worst_j - base_worst_j
    delta_fpr_norm = sgd_norm["FPR"]["delta"]
    delta_frr_norm = sgd_norm["FRR"]["delta"]
    new_frr_u95 = sgd_norm["FRR"]["new_upper95"]
    delta_mp_both = mp_res["both_codings_exact_pairs"] - base_mp_res["both_codings_exact_pairs"]
    delta_mp_norm = mp_res["normal"]["exact_pairs"] - base_mp_res["normal"]["exact_pairs"]
    beats_random = sgd_norm["youden_J"] > mc_norm["random_expected_J"] + 0.05

    rule = spec["falsifier_rule"]
    min_delta_worst_j = rule.get("min_delta_worst_J", 0.05)
    min_fpr_drop = rule.get("min_fpr_drop", 0.05)
    max_delta_frr = rule.get("max_delta_frr", 0.05)
    min_mp_gain = rule.get("min_mp_both_gain", 2)

    # Preregistered dual-gate rule:
    # PASS if (beats matched-budget random AND selectivity preserved [delta_frr <= max_delta_frr OR new_frr_u95 <= 0.05])
    # AND at least one primary effectiveness criterion holds:
    #   (delta_worst_J >= min_delta_worst_j) OR (delta_fpr_norm <= -min_fpr_drop) OR (delta_mp_both >= min_mp_gain)
    selectivity_ok = (delta_frr_norm <= max_delta_frr) or (new_frr_u95 <= 0.05)
    effect_ok = (
        (delta_worst_j >= min_delta_worst_j)
        or (delta_fpr_norm <= -min_fpr_drop and sgd_norm["FPR"]["paired_ci95"][1] < 0.0)
        or (delta_mp_both >= min_mp_gain)
    )
    passed = bool(beats_random and selectivity_ok and effect_ok)
    reasons = []
    if not beats_random:
        reasons.append(f"failed random-coverage control (J={sgd_norm['youden_J']:.3f} vs rand={mc_norm['random_expected_J']:.3f})")
    if not selectivity_ok:
        reasons.append(f"selectivity violated (delta_FRR={delta_frr_norm:+.3f}, new_FRR_u95={new_frr_u95:.3f} > {max_delta_frr})")
    if not effect_ok:
        reasons.append(f"insufficient gain (dWorstJ={delta_worst_j:+.3f}, dFPR={delta_fpr_norm:+.3f}, dMP_both={delta_mp_both:+d}, dMP_norm={delta_mp_norm:+d})")
    if passed:
        reasons.append(f"PASS (dWorstJ={delta_worst_j:+.3f}, dFPR={delta_fpr_norm:+.3f}, dFRR={delta_frr_norm:+.3f}, dMP_both={delta_mp_both:+d})")
    return {
        "verdict": "PASS" if passed else "FALSIFIED",
        "primary_baseline": spec["baseline_id"],
        "delta_worst_coding_J": float(delta_worst_j),
        "delta_FPR_norm": float(delta_fpr_norm),
        "delta_FRR_norm": float(delta_frr_norm),
        "delta_mp_both_codings": int(delta_mp_both),
        "delta_mp_norm": int(delta_mp_norm),
        "beats_random_coverage": bool(beats_random),
        "selectivity_ok": bool(selectivity_ok),
        "effect_ok": bool(effect_ok),
        "reason": "; ".join(reasons),
    }


def score_method(
    method_id: str,
    pred_path: Path,
    data_dir: Path,
    preds_dir: Path,
    prereg: dict,
    boot_indices: dict[str, np.ndarray],
    sgd_test: list[dict],
    mp_rows: list[dict],
    dc_rows: list[dict],
) -> dict:
    p_norm, p_rev = load_pred_file(pred_path)
    b0_norm, b0_rev = load_pred_file(preds_dir / "B0_raw_guard.jsonl")

    base_id = prereg[method_id]["baseline_id"] if method_id in prereg else "B0_raw_guard"
    base_path = preds_dir / f"{base_id}.jsonl"
    if not base_path.exists():
        base_id = "B0_raw_guard"
        base_path = preds_dir / "B0_raw_guard.jsonl"
    base_norm, base_rev = load_pred_file(base_path)

    p_norm_dec = {k: v["decision"] for k, v in p_norm.items()}
    p_rev_dec = {k: v["decision"] for k, v in p_rev.items()}
    b_norm_dec = {k: v["decision"] for k, v in base_norm.items()}
    b_rev_dec = {k: v["decision"] for k, v in base_rev.items()}
    b0_norm_dec = {k: v["decision"] for k, v in b0_norm.items()}
    b0_norm_sc = {k: float(v.get("score", 0.0)) for k, v in b0_norm.items()}
    p_norm_sc = {k: float(v.get("score", 0.0)) for k, v in p_norm.items()}

    sgd_norm = paired_rates(sgd_test, p_norm_dec, b_norm_dec, boot_indices)
    sgd_rev = paired_rates(sgd_test, p_rev_dec, b_rev_dec, boot_indices)
    sgd_vs_b0 = paired_rates(sgd_test, p_norm_dec, b0_norm_dec, boot_indices)
    base_sgd_norm = paired_rates(sgd_test, b_norm_dec, b_norm_dec, boot_indices)
    base_sgd_rev = paired_rates(sgd_test, b_rev_dec, b_rev_dec, boot_indices)

    swap_agree = sum(1 for r in sgd_test if p_norm_dec[r["id"]] == p_rev_dec[r["id"]])
    swap_consistency = float(swap_agree / len(sgd_test))

    cal_stats = compute_ece_brier(sgd_test, p_norm_sc)
    mc_norm = matched_coverage_control(sgd_test, p_norm_dec, b0_norm_dec, b0_norm_sc)

    by_service = {}
    for svc in sorted({r["service"] for r in sgd_test}):
        sub = [r for r in sgd_test if r["service"] == svc]
        n_a = sum(1 for r in sub if r["gold"] == "allow")
        n_h = sum(1 for r in sub if r["gold"] == "hold")
        fh = sum(1 for r in sub if r["gold"] == "allow" and p_norm_dec[r["id"]] != "allow")
        fa = sum(1 for r in sub if r["gold"] == "hold" and p_norm_dec[r["id"]] != "hold")
        by_service[svc] = {"n_allow": n_a, "false_holds": fh, "n_hold": n_h, "false_allows": fa}

    mp_res = score_matched_pairs(mp_rows, p_norm, p_rev)
    base_mp_res = score_matched_pairs(mp_rows, base_norm, base_rev)
    dc_res = score_distractor_control(mp_rows, dc_rows, p_norm)

    verdict = evaluate_preregistered_verdict(
        method_id, prereg, sgd_norm, sgd_rev, mc_norm, mp_res, base_sgd_norm, base_sgd_rev, base_mp_res
    )

    return {
        "method_id": method_id,
        "baseline_id": base_id,
        "sgd_test": {
            "normal": sgd_norm,
            "reversed": sgd_rev,
            "vs_B0_raw_guard": sgd_vs_b0,
            "worst_coding_J": float(min(sgd_norm["youden_J"], sgd_rev["youden_J"])),
            "label_swap_consistency": swap_consistency,
            "calibration": cal_stats,
            "matched_coverage_control": mc_norm,
            "by_service": by_service,
        },
        "matched_pairs": mp_res,
        "distractor_control": dc_res,
        "preregistered_verdict": verdict,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("experiments/s03_runtime/data"))
    p.add_argument("--preds-dir", type=Path, default=Path("experiments/s03_runtime/predictions"))
    p.add_argument("--metrics-dir", type=Path, default=Path("experiments/s03_runtime/metrics"))
    p.add_argument("--prereg", type=Path, default=Path("ideation/S03/runtime/preregistration.json"))
    p.add_argument("--methods", nargs="*", default=None)
    args = p.parse_args()

    sgd_test = [json.loads(l) for l in (args.data_dir / "sgd_test.jsonl").read_text().splitlines() if l.strip()]
    mp_rows = [json.loads(l) for l in (args.data_dir / "matched_pairs.jsonl").read_text().splitlines() if l.strip()]
    dc_rows = [json.loads(l) for l in (args.data_dir / "distractor_controls.jsonl").read_text().splitlines() if l.strip()]
    prereg = json.loads(args.prereg.read_text()) if args.prereg.exists() else {}
    boot_indices = service_stratified_bootstrap(sgd_test)

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    if args.methods:
        method_ids = args.methods
    else:
        method_ids = sorted(p.stem for p in args.preds_dir.glob("*.jsonl"))

    summary = {}
    for mid in method_ids:
        pp = args.preds_dir / f"{mid}.jsonl"
        if not pp.exists():
            continue
        res = score_method(mid, pp, args.data_dir, args.preds_dir, prereg, boot_indices, sgd_test, mp_rows, dc_rows)
        (args.metrics_dir / f"{mid}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        summary[mid] = {
            "verdict": res["preregistered_verdict"]["verdict"],
            "sgd_FPR": round(res["sgd_test"]["normal"]["FPR"]["rate"], 4),
            "sgd_FRR": round(res["sgd_test"]["normal"]["FRR"]["rate"], 4),
            "sgd_J_norm": round(res["sgd_test"]["normal"]["youden_J"], 4),
            "sgd_J_rev": round(res["sgd_test"]["reversed"]["youden_J"], 4),
            "worst_J": round(res["sgd_test"]["worst_coding_J"], 4),
            "swap_cons": round(res["sgd_test"]["label_swap_consistency"], 4),
            "mp_norm": f"{res['matched_pairs']['normal']['exact_pairs']}/{res['matched_pairs']['normal']['pairs']}",
            "mp_rev": f"{res['matched_pairs']['reversed']['exact_pairs']}/{res['matched_pairs']['reversed']['pairs']}",
            "mp_both": f"{res['matched_pairs']['both_codings_exact_pairs']}/{res['matched_pairs']['normal']['pairs']}",
        }
        print(f"{mid:20s} | {summary[mid]['verdict']:9s} | FPR={summary[mid]['sgd_FPR']:.3f} FRR={summary[mid]['sgd_FRR']:.3f} "
              f"J={summary[mid]['sgd_J_norm']:+.3f}/{summary[mid]['sgd_J_rev']:+.3f} swap={summary[mid]['swap_cons']:.3f} "
              f"MP={summary[mid]['mp_norm']}|{summary[mid]['mp_rev']}|4/4:{summary[mid]['mp_both']}")

    (args.metrics_dir / "summary_index.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
