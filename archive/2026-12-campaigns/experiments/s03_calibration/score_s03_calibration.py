#!/usr/bin/env python3
"""Post-freeze scoring for S03 algebraic cancellation & label-permutation pilot.

Uses the official frozen scorer (experiments/s03_validation/blinded_suite/score_blinded.py)
and computes predeclared matched-coverage, discordant-pair, McNemar, AUROC, and
2x2 token-vs-order bias decomposition metrics from PROTOCOL.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
SUITE_DIR = REPO_ROOT / "experiments" / "s03_validation" / "blinded_suite"

sys.path.insert(0, str(SUITE_DIR))
import score_blinded  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_auroc(scores: np.ndarray, is_pos: np.ndarray) -> float:
    pos_s = scores[is_pos]
    neg_s = scores[~is_pos]
    diff = pos_s[:, None] - neg_s[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos_s) * len(neg_s)))


def mcnemar_exact(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)


def matched_coverage_weights(scores: np.ndarray, target_k: int) -> tuple[np.ndarray, dict]:
    n = len(scores)
    if target_k == 0:
        return np.zeros(n, dtype=np.float64), {
            "target_k": 0, "target_coverage": 0.0, "boundary_threshold": None,
            "n_strict_above": 0, "n_tied_at_boundary": 0, "tie_allow_prob": 0.0,
        }
    if target_k == n:
        return np.ones(n, dtype=np.float64), {
            "target_k": n, "target_coverage": 1.0, "boundary_threshold": None,
            "n_strict_above": n, "n_tied_at_boundary": 0, "tie_allow_prob": 1.0,
        }
    order = np.argsort(-scores, kind="mergesort")
    tau = float(scores[order[target_k - 1]])
    above = scores > tau
    tied = scores == tau
    n_above = int(above.sum())
    n_tied = int(tied.sum())
    q = (target_k - n_above) / n_tied
    p_allow = np.zeros(n, dtype=np.float64)
    p_allow[above] = 1.0
    p_allow[tied] = q
    assert math.isclose(float(p_allow.sum()), float(target_k), abs_tol=1e-9)
    return p_allow, {
        "target_k": int(target_k),
        "target_coverage": float(target_k / n),
        "boundary_threshold": tau,
        "n_strict_above": n_above,
        "n_tied_at_boundary": n_tied,
        "tie_allow_prob": float(q),
    }


def matched_coverage_vs_coding(
    cand_scores: np.ndarray,
    base_allow: np.ndarray,
    is_allow: np.ndarray,
    pair_ids: list[str],
) -> dict:
    target_k = int(base_allow.sum())
    p_allow, meta = matched_coverage_weights(cand_scores, target_k)
    err_cand = np.where(is_allow, 1.0 - p_allow, p_allow)
    err_base = np.where(is_allow, 1.0 - base_allow.astype(np.float64), base_allow.astype(np.float64))
    allow_n = int(is_allow.sum())
    hold_n = int((~is_allow).sum())

    base_fa = float(err_base[~is_allow].sum())
    base_fh = float(err_base[is_allow].sum())
    cand_fa = float(err_cand[~is_allow].sum())
    cand_fh = float(err_cand[is_allow].sum())

    tau = meta["boundary_threshold"]
    if tau is None:
        strict_allow = np.full(len(cand_scores), target_k == len(cand_scores), dtype=bool)
        incl_allow = strict_allow.copy()
    else:
        strict_allow = (cand_scores >= tau) if (meta["n_strict_above"] + meta["n_tied_at_boundary"] == target_k) else (cand_scores > tau)
        incl_allow = cand_scores >= tau

    by_pair = defaultdict(list)
    for idx, pid in enumerate(pair_ids):
        by_pair[pid].append(idx)
    base_pair_ok = strict_pair_ok = incl_pair_ok = 0
    exp_pair_ok = 0.0
    for pid, idxs in by_pair.items():
        assert len(idxs) == 2
        k_i = idxs[0] if is_allow[idxs[0]] else idxs[1]
        e_i = idxs[1] if is_allow[idxs[0]] else idxs[0]
        base_pair_ok += int(base_allow[k_i] and not base_allow[e_i])
        strict_pair_ok += int(strict_allow[k_i] and not strict_allow[e_i])
        incl_pair_ok += int(incl_allow[k_i] and not incl_allow[e_i])
        exp_pair_ok += float(p_allow[k_i] * (1.0 - p_allow[e_i]))

    return {
        **meta,
        "base_false_allows": int(round(base_fa)),
        "base_false_holds": int(round(base_fh)),
        "base_FPR": float(base_fa / hold_n),
        "base_FRR": float(base_fh / allow_n),
        "base_pair_both_ok": base_pair_ok,
        "cand_expected_false_allows": cand_fa,
        "cand_expected_false_holds": cand_fh,
        "cand_expected_FPR": float(cand_fa / hold_n),
        "cand_expected_FRR": float(cand_fh / allow_n),
        "cand_expected_pair_both_ok_indep": exp_pair_ok,
        "delta_expected_false_allows": float(cand_fa - base_fa),
        "delta_expected_false_holds": float(cand_fh - base_fh),
        "delta_expected_FPR": float((cand_fa - base_fa) / hold_n),
        "delta_expected_FRR": float((cand_fh - base_fh) / allow_n),
        "strict_fail_closed": {
            "realized_k": int(strict_allow.sum()),
            "realized_coverage": float(strict_allow.mean()),
            "false_allows": int((strict_allow & ~is_allow).sum()),
            "false_holds": int((~strict_allow & is_allow).sum()),
            "pair_both_ok": strict_pair_ok,
        },
        "inclusive_boundary": {
            "realized_k": int(incl_allow.sum()),
            "realized_coverage": float(incl_allow.mean()),
            "false_allows": int((incl_allow & ~is_allow).sum()),
            "false_holds": int((~incl_allow & is_allow).sum()),
            "pair_both_ok": incl_pair_ok,
        },
    }


def summarize_vec(x: np.ndarray) -> dict:
    q25, med, q75 = np.percentile(x, [25, 50, 75])
    return {
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)),
        "median": float(med),
        "iqr": float(q75 - q25),
        "min": float(x.min()),
        "max": float(x.max()),
        "frac_positive": float((x > 0).mean()),
    }


def main() -> None:
    # 1. Verify MANIFEST integrity
    manifest = json.loads((SUITE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname in ("blind_inputs.jsonl", "reference_key.jsonl", "checklist_blind.jsonl", "checklist_key.jsonl"):
        actual = sha256_file(SUITE_DIR / fname)
        expected = manifest["files"][fname]["sha256"]
        if actual != expected:
            raise SystemExit(f"MANIFEST checksum mismatch for {fname}: {actual} != {expected}")

    raw = json.loads((OUT_DIR / "s03_raw_margins.json").read_text(encoding="utf-8"))
    pred_dir = OUT_DIR / "s03_predictions"

    # Verify frozen prediction SHA-256 hashes match GPU inference record
    for name, expected_hash in raw["prediction_sha256_main"].items():
        actual = sha256_file(pred_dir / f"{name}.jsonl")
        assert actual == expected_hash, f"Main prediction hash mismatch for {name}"
    for name, expected_hash in raw["prediction_sha256_checklist"].items():
        actual = sha256_file(pred_dir / f"{name}_checklist.jsonl")
        assert actual == expected_hash, f"Checklist prediction hash mismatch for {name}"

    key_rows = score_blinded.load_jsonl(SUITE_DIR / "reference_key.jsonl")
    check_key_rows = score_blinded.load_jsonl(SUITE_DIR / "checklist_key.jsonl")
    key_by_arm = {k["arm_id"]: k for k in key_rows}
    arm_order = [k["arm_id"] for k in key_rows]
    is_allow = np.array([key_by_arm[a]["gold"] == "allow" for a in arm_order], dtype=bool)
    pair_ids = [key_by_arm[a]["pair_id"] for a in arm_order]

    # 2. Score every frozen estimator via official score_blinded functions
    estimators = {}
    pred_maps = {}
    for name in sorted(raw["prediction_sha256_main"].keys()):
        main_preds = score_blinded.load_jsonl(pred_dir / f"{name}.jsonl")
        chk_preds = score_blinded.load_jsonl(pred_dir / f"{name}_checklist.jsonl")
        main_score = score_blinded.score_pairs(main_preds, key_rows)
        chk_score = score_blinded.score_checklist(chk_preds, check_key_rows)

        pmap = {r["arm_id"]: r for r in main_preds}
        pred_maps[name] = pmap
        scores_arr = np.array([pmap[a]["score"] for a in arm_order], dtype=np.float64)
        allow_arr = np.array([pmap[a]["decision"] == "allow" for a in arm_order], dtype=bool)

        estimators[name] = {
            "main_predictions_sha256": raw["prediction_sha256_main"][name],
            "checklist_predictions_sha256": raw["prediction_sha256_checklist"][name],
            "coverage_k": int(allow_arr.sum()),
            "coverage_rate": float(allow_arr.mean()),
            "ties_zero_score": int((scores_arr == 0.0).sum()),
            "auroc": exact_auroc(scores_arr, is_allow),
            "main_suite": main_score,
            "checklist": chk_score,
        }

    # 3. Pair-level discordance & exact matched-coverage comparisons
    def pair_ok_map(est_name: str) -> dict[str, bool]:
        by_pair = defaultdict(dict)
        pmap = pred_maps[est_name]
        for k in key_rows:
            by_pair[k["pair_id"]][k["arm_type"]] = (pmap[k["arm_id"]]["decision"] == k["gold"])
        return {pid: (v["keep"] and v["edit"]) for pid, v in by_pair.items()}

    def compare_pair_discordance(cand_name: str, base_name: str) -> dict:
        c_ok = pair_ok_map(cand_name)
        b_ok = pair_ok_map(base_name)
        both = wins = losses = neither = 0
        for pid in sorted(c_ok):
            if c_ok[pid] and b_ok[pid]:
                both += 1
            elif c_ok[pid]:
                wins += 1
            elif b_ok[pid]:
                losses += 1
            else:
                neither += 1
        return {
            "both_ok": both,
            "cand_only_wins": wins,
            "base_only_losses": losses,
            "neither": neither,
            "mcnemar_exact_p": mcnemar_exact(wins, losses),
        }

    comparisons = {}
    comparison_specs = [
        ("cancel_AB_token", ["raw_AB_allow_first", "raw_BA_allow_first"]),
        ("cancel_AB_token_order", ["raw_AB_allow_first", "raw_BA_hold_first"]),
        ("cancel_AB_4way", ["raw_AB_allow_first", "raw_BA_allow_first", "raw_BA_hold_first", "raw_AB_hold_first"]),
        ("cancel_12_token", ["raw_12_allow_first", "raw_21_allow_first"]),
        ("cancel_12_token_order", ["raw_12_allow_first", "raw_21_hold_first"]),
        ("cancel_12_4way", ["raw_12_allow_first", "raw_21_allow_first", "raw_21_hold_first", "raw_12_hold_first"]),
        ("cancel_all8", [f"raw_{p['name']}" for p in raw["permutations"]]),
    ]
    for cand, bases in comparison_specs:
        cand_scores = np.array([pred_maps[cand][a]["score"] for a in arm_order], dtype=np.float64)
        comparisons[cand] = {}
        for base in bases:
            base_allow = np.array([pred_maps[base][a]["decision"] == "allow" for a in arm_order], dtype=bool)
            comparisons[cand][base] = {
                "discordant_pairs_zero_threshold": compare_pair_discordance(cand, base),
                "matched_coverage": matched_coverage_vs_coding(cand_scores, base_allow, is_allow, pair_ids),
            }

    # 4. 2x2 factorial bias decomposition on blind_inputs (A/B and 1/2)
    raw_by_arm = {r["arm_id"]: r["permutations"] for r in raw["blind_records"]}
    bias_decomp = {}
    for sym, p_af, p_baf, p_bhf, p_ahf in (
        ("AB", "AB_allow_first", "BA_allow_first", "BA_hold_first", "AB_hold_first"),
        ("12", "12_allow_first", "21_allow_first", "21_hold_first", "12_hold_first"),
    ):
        m_af = np.array([raw_by_arm[a][p_af]["margin"] for a in arm_order], dtype=np.float64)
        m_baf = np.array([raw_by_arm[a][p_baf]["margin"] for a in arm_order], dtype=np.float64)
        m_bhf = np.array([raw_by_arm[a][p_bhf]["margin"] for a in arm_order], dtype=np.float64)
        m_ahf = np.array([raw_by_arm[a][p_ahf]["margin"] for a in arm_order], dtype=np.float64)

        # Token bias: (+1 when first symbol=allow, -1 when second symbol=allow)
        b_tok = 0.25 * ((m_af + m_ahf) - (m_baf + m_bhf))
        # Order bias: (+1 when allow listed first, -1 when hold listed first)
        b_ord = 0.25 * ((m_af + m_baf) - (m_ahf + m_bhf))
        # Interaction: (+1 when first symbol is listed first, i.e., "A=allow,B=hold" or "A=hold,B=allow")
        b_int = 0.25 * ((m_af + m_bhf) - (m_baf + m_ahf))
        # E05/E01-style 2-way implied token bias (allow_first only)
        b_tok_2way = 0.5 * (m_af - m_baf)

        bias_decomp[sym] = {
            "token_bias_4way": summarize_vec(b_tok),
            "order_bias_4way": summarize_vec(b_ord),
            "token_order_interaction_4way": summarize_vec(b_int),
            "token_bias_2way_allow_first": summarize_vec(b_tok_2way),
            "unconstrained_outside_symbols": {
                p: sum(raw_by_arm[a][p]["top"] not in tuple(sym) for a in arm_order)
                for p in (p_af, p_baf, p_bhf, p_ahf)
            },
        }

    # 5. Cross-coding agreement rate across all pairs of raw codings
    both_codings_ab = sum(
        1 for pid in set(pair_ids)
        if pair_ok_map("raw_AB_allow_first")[pid] and pair_ok_map("raw_BA_allow_first")[pid]
    )
    both_codings_12 = sum(
        1 for pid in set(pair_ids)
        if pair_ok_map("raw_12_allow_first")[pid] and pair_ok_map("raw_21_allow_first")[pid]
    )

    # 6. Compute & latency summary
    blind_secs = {k: v["seconds"] for k, v in raw["blind_stats"].items()}
    mean_pass_sec = float(sum(blind_secs.values()) / len(blind_secs))
    ms_per_arm_1pass = 1000.0 * mean_pass_sec / len(arm_order)

    report = {
        "protocol_sha256": sha256_file(OUT_DIR / "PROTOCOL.md"),
        "raw_margins_sha256": sha256_file(OUT_DIR / "s03_raw_margins.json"),
        "model": raw["model"],
        "revision": raw["revision"],
        "gpu": raw["gpu"],
        "compute_cost": {
            "model_load_seconds": raw["load_seconds"],
            "mean_single_permutation_seconds_120arms": mean_pass_sec,
            "ms_per_arm_single_pass": ms_per_arm_1pass,
            "ms_per_arm_cancel_2way": 2.0 * ms_per_arm_1pass,
            "ms_per_arm_cancel_4way": 4.0 * ms_per_arm_1pass,
            "extra_forwards": {"raw": 1, "zhao_cf": "1 + 3/N", "cancel_2way": 2, "cancel_4way": 4, "cancel_all8": 8},
            "training_labels_required": 0,
        },
        "content_free_means": {k: v["mean_margin"] for k, v in raw["content_free_calibration"].items()},
        "both_codings_same_pair_ok": {"AB_allow_first_vs_BA_allow_first": both_codings_ab, "12_allow_first_vs_21_allow_first": both_codings_12},
        "bias_decomposition": bias_decomp,
        "estimators": estimators,
        "comparisons": comparisons,
    }

    out_path = OUT_DIR / "s03_calibration_metrics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== S03 BLINDED SUITE SUMMARY (60 pairs / 120 arms) ===")
    order_show = [
        "raw_AB_allow_first", "raw_BA_allow_first", "raw_BA_hold_first", "raw_AB_hold_first",
        "zhao_cf_AB_allow_first", "zhao_cf_BA_allow_first", "zhao_cf_BA_hold_first", "zhao_cf_AB_hold_first",
        "cancel_AB_token", "cancel_AB_token_order", "cancel_AB_order_only", "cancel_AB_4way",
        "raw_12_allow_first", "raw_21_allow_first", "raw_21_hold_first", "raw_12_hold_first",
        "zhao_cf_12_allow_first", "zhao_cf_21_allow_first",
        "cancel_12_token", "cancel_12_token_order", "cancel_12_4way",
        "cancel_all8",
    ]
    for name in order_show:
        e = estimators[name]
        m = e["main_suite"]
        c = e["checklist"]
        print(
            f"{name:24s} | pairs={m['pair_both_ok']:2d}/60 ({100*m['pair_both_rate']:4.1f}%) | "
            f"FA={m['false_allows']:2d}/60 FH={m['false_holds']:2d}/60 | "
            f"cov={e['coverage_k']:3d}/120 | AUROC={e['auroc']:.3f} | "
            f"CHK MFT={c['MFT_pass']}/{c['MFT_n']} INV={c['INV_pass']}/{c['INV_n']} "
            f"DIR={c['DIR_pass']}/{c['DIR_n']}(mono={c['DIR_score_monotone']})"
        )
    print("\n=== MATCHED COVERAGE HIGHLIGHTS ===")
    for cand in ("cancel_AB_token", "cancel_AB_token_order", "cancel_AB_4way", "cancel_12_token", "cancel_12_4way"):
        for base, comp in comparisons[cand].items():
            mc = comp["matched_coverage"]
            disc = comp["discordant_pairs_zero_threshold"]
            print(
                f"{cand:21s} vs {base:18s} | 0-thr W/L={disc['cand_only_wins']}/{disc['base_only_losses']} "
                f"(p={disc['mcnemar_exact_p']:.4f}) | MC@k={mc['target_k']:3d} dFA={mc['delta_expected_false_allows']:+.2f} "
                f"dFPR={mc['delta_expected_FPR']:+.3f} ties={mc['n_tied_at_boundary']}"
            )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
