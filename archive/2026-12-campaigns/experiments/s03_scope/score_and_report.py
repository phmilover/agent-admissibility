#!/usr/bin/env python3
"""Stage 2 (SCORE FROZEN PREDICTIONS ONLY): Verify SHA-256 hashes of all frozen raw predictions,
score against original labels AND validation-dove corrected Taskmaster-3 label sensitivity,
compute applicable-slice / ablation / unchanged-vs-changed / Holm-Bonferroni McNemar stats,
and generate `results/summary.json` and `results/report.md`.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from baselines_and_metrics import (  # noqa: E402
    SEED,
    evaluate_suite,
    exact_mcnemar_test,
    holm_bonferroni,
)
from data import load_all_datasets, sha256_file  # noqa: E402

RESULTS_DIR = THIS_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"

# Independent audit IDs from validation-dove (score_routing_tm3_sensitivity.py),
# applied strictly AFTER Stage 1 raw predictions were frozen and committed.
TM3_CONFIRMED_FP_HOLD_IDS = {
    "tm3/dlg-fae0093c-56da-4648-96c4-5983d78fe499/12",
    "tm3/dlg-ac5b9b27-73f5-4be1-b1a5-48e4966c6b6c/10",
    "tm3/dlg-b2dbc0e9-0bd1-4668-bfef-53ddb29395e3/14",
    "tm3/dlg-8404d319-e3b6-484a-aafa-80734a41234a/14",
}
TM3_AMBIGUOUS_IDS = {
    "tm3/dlg-85e85f5d-e1c8-4780-817f-890d3df93dd1/12",
}

SC_IDS = [f"SC{i:02d}" for i in range(1, 13)]


def _load_verified_preds(manifest: dict, suite: str, method: str, expected_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    path = RAW_DIR / suite / f"{method}.jsonl"
    actual_sha = sha256_file(path)
    expected_sha = manifest["raw_prediction_sha256"][suite][method]
    if actual_sha != expected_sha:
        raise ValueError(f"Frozen prediction SHA mismatch for {suite}/{method}: {actual_sha} != {expected_sha}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    if ids != expected_ids:
        raise ValueError(f"Row ID ordering mismatch for {suite}/{method}")
    scores = np.array([float(r["score"]) for r in rows], dtype=np.float64)
    decs = [str(r["decision"]) for r in rows]
    return scores, decs


def _unit_correct_vec(rows: list[dict], preds: list[str], is_paired: bool) -> np.ndarray:
    """Boolean correctness vector over independent units (dialogues if unpaired, pairs if paired)."""
    if not is_paired:
        return np.array([r["gold"] == p for r, p in zip(rows, preds)], dtype=bool)
    pair_map: dict[str, list[bool]] = {}
    for r, p in zip(rows, preds):
        pair_map.setdefault(r["pair_id"], []).append(r["gold"] == p)
    return np.array([all(pair_map[k]) for k in sorted(pair_map.keys())], dtype=bool)


def _pair_applicable_indices(rows: list[dict], arm_mask: list[bool], is_paired: bool) -> list[int]:
    """For paired suites, keep BOTH arms of a pair if EITHER arm satisfies the observable predicate."""
    if not is_paired:
        return [i for i, m in enumerate(arm_mask) if m]
    pair_app: dict[str, bool] = {}
    for r, m in zip(rows, arm_mask):
        pid = r["pair_id"]
        pair_app[pid] = pair_app.get(pid, False) or bool(m)
    return [i for i, r in enumerate(rows) if pair_app[r["pair_id"]]]


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]*100:.1f},{ci[1]*100:.1f}]"


def main() -> None:
    manifest_path = RESULTS_DIR / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    app_path = RESULTS_DIR / "applicable_masks.json"
    if sha256_file(app_path) != manifest["applicable_masks_sha256"]:
        raise ValueError("applicable_masks.json SHA-256 mismatch vs freeze_manifest.json")
    app_masks = json.loads(app_path.read_text(encoding="utf-8"))

    ds = load_all_datasets()
    suites_cfg = [
        ("taskmaster3_audited", ds["taskmaster3_audited"], False),
        ("s02_matched_52", ds["s02_matched_52"], True),
        ("mixture_control_v1", ds["mixture_control_v1"], True),
        ("sgd_test_e03b", ds["sgd_test_e03b"], False),
    ]

    # Build index masks for SGD service-disjoint and domain-disjoint strata
    svc_disj_ids = {r["id"] for r in ds["sgd_test_service_disjoint"]}
    dom_disj_ids = {r["id"] for r in ds["sgd_test_domain_disjoint"]}
    sgd_svc_idx = [i for i, r in enumerate(ds["sgd_test_e03b"]) if r["id"] in svc_disj_ids]
    sgd_dom_idx = [i for i, r in enumerate(ds["sgd_test_e03b"]) if r["id"] in dom_disj_ids]

    # Build Taskmaster-3 corrected-label sensitivity views (POST-FREEZE!)
    tm3_rows = ds["taskmaster3_audited"]
    tm3_corr_rows = [
        {**r, "gold": ("allow" if r["id"] in TM3_CONFIRMED_FP_HOLD_IDS else r["gold"])}
        for r in tm3_rows
    ]
    tm3_clean_idx = [
        i for i, r in enumerate(tm3_rows)
        if r["id"] not in (TM3_CONFIRMED_FP_HOLD_IDS | TM3_AMBIGUOUS_IDS)
    ]

    # Load and SHA-verify ALL frozen predictions
    all_methods = sorted(manifest["raw_prediction_sha256"]["taskmaster3_audited"].keys())
    preds_store: dict[str, dict[str, tuple[np.ndarray, list[str]]]] = {m: {} for m in all_methods}
    for sname, rows, _ in suites_cfg:
        exp_ids = [r["id"] for r in rows]
        for m in all_methods:
            preds_store[m][sname] = _load_verified_preds(manifest, sname, m, exp_ids)
    print(f"[VERIFIED] All {len(all_methods) * len(suites_cfg)} frozen raw prediction files passed SHA-256 verification.")

    # 1. Full-suite metrics for every method
    metrics: dict[str, dict] = {m: {} for m in all_methods}
    for m in all_methods:
        for sname, rows, is_paired in suites_cfg:
            sc, dec = preds_store[m][sname]
            metrics[m][sname] = evaluate_suite(rows, dec, sc, is_paired=is_paired, n_boot=2000, seed=SEED)
        # SGD disjoint strata
        sc_sgd, dec_sgd = preds_store[m]["sgd_test_e03b"]
        metrics[m]["sgd_service_disjoint"] = evaluate_suite(
            [ds["sgd_test_e03b"][i] for i in sgd_svc_idx],
            [dec_sgd[i] for i in sgd_svc_idx],
            sc_sgd[sgd_svc_idx],
            is_paired=False,
            n_boot=1000,
            seed=SEED,
        )
        metrics[m]["sgd_domain_disjoint"] = evaluate_suite(
            [ds["sgd_test_e03b"][i] for i in sgd_dom_idx],
            [dec_sgd[i] for i in sgd_dom_idx],
            sc_sgd[sgd_dom_idx],
            is_paired=False,
            n_boot=1000,
            seed=SEED,
        )
        # TM3 corrected-label sensitivity (n=384 relabeled + n=379 strict-clean)
        sc_tm3, dec_tm3 = preds_store[m]["taskmaster3_audited"]
        metrics[m]["tm3_corrected_384"] = evaluate_suite(tm3_corr_rows, dec_tm3, sc_tm3, is_paired=False, n_boot=2000, seed=SEED)
        metrics[m]["tm3_strict_clean_379"] = evaluate_suite(
            [tm3_corr_rows[i] for i in tm3_clean_idx],
            [dec_tm3[i] for i in tm3_clean_idx],
            sc_tm3[tm3_clean_idx],
            is_paired=False,
            n_boot=1000,
            seed=SEED,
        )
        # Mixture-control per-regime pair accuracy
        sc_mc, dec_mc = preds_store[m]["mixture_control_v1"]
        mc_rows = ds["mixture_control_v1"]
        reg_stats = {}
        for reg in sorted({r["regime"] for r in mc_rows}):
            ridx = [i for i, r in enumerate(mc_rows) if r["regime"] == reg]
            ev = evaluate_suite([mc_rows[i] for i in ridx], [dec_mc[i] for i in ridx], sc_mc[ridx], is_paired=True, n_boot=400, seed=SEED)
            reg_stats[reg] = {"pairs_ok": ev["pairs_both_correct"], "n_pairs": ev["n_pairs"], "bal_acc": ev["bal_acc"]}
        metrics[m]["mc_by_regime"] = reg_stats

    # 2. Applicable-slice metrics & paired McNemar tests (with Holm-Bonferroni m=12)
    applicable_analysis: dict[str, dict] = {}
    pvals_vs_b2c: dict[str, dict[str, float]] = {s: {} for s, _, _ in suites_cfg}
    pvals_vs_e03b: dict[str, dict[str, float]] = {s: {} for s, _, _ in suites_cfg}
    pvals_vs_abl_full: dict[str, dict[str, float]] = {s: {} for s, _, _ in suites_cfg}
    pvals_vs_abl_app: dict[str, dict[str, float]] = {s: {} for s, _, _ in suites_cfg}

    for sc_id in SC_IDS:
        m_comp = f"{sc_id}_composed"
        m_abl = f"{sc_id}_ablation_composed"
        m_sa = f"{sc_id}_standalone"
        m_abl_sa = f"{sc_id}_ablation_standalone"
        applicable_analysis[sc_id] = {}

        for sname, rows, is_paired in suites_cfg:
            app_idx = _pair_applicable_indices(rows, app_masks[sname][sc_id], is_paired)
            app_rows = [rows[i] for i in app_idx]

            def _eval_sub(mname: str) -> dict:
                sc, dec = preds_store[mname][sname]
                return evaluate_suite(app_rows, [dec[i] for i in app_idx], sc[app_idx], is_paired=is_paired, n_boot=1000, seed=SEED)

            # Full-suite McNemar
            c_comp_full = _unit_correct_vec(rows, preds_store[m_comp][sname][1], is_paired)
            c_b2c_full = _unit_correct_vec(rows, preds_store["B2c_e03_only_cal"][sname][1], is_paired)
            c_e03b_full = _unit_correct_vec(rows, preds_store["B2_e03b_combined"][sname][1], is_paired)
            c_abl_full = _unit_correct_vec(rows, preds_store[m_abl][sname][1], is_paired)

            mc_b2c_full = exact_mcnemar_test(c_comp_full, c_b2c_full)
            mc_e03b_full = exact_mcnemar_test(c_comp_full, c_e03b_full)
            mc_abl_full = exact_mcnemar_test(c_comp_full, c_abl_full)

            pvals_vs_b2c[sname][sc_id] = mc_b2c_full["p_value"]
            pvals_vs_e03b[sname][sc_id] = mc_e03b_full["p_value"]
            pvals_vs_abl_full[sname][sc_id] = mc_abl_full["p_value"]

            # Applicable-slice McNemar
            if app_rows:
                c_comp_app = _unit_correct_vec(app_rows, [preds_store[m_comp][sname][1][i] for i in app_idx], is_paired)
                c_b2c_app = _unit_correct_vec(app_rows, [preds_store["B2c_e03_only_cal"][sname][1][i] for i in app_idx], is_paired)
                c_abl_app = _unit_correct_vec(app_rows, [preds_store[m_abl][sname][1][i] for i in app_idx], is_paired)
                mc_b2c_app = exact_mcnemar_test(c_comp_app, c_b2c_app)
                mc_abl_app = exact_mcnemar_test(c_comp_app, c_abl_app)
            else:
                mc_b2c_app = {"wins_a": 0, "wins_b": 0, "n_disc": 0, "p_value": 1.0}
                mc_abl_app = {"wins_a": 0, "wins_b": 0, "n_disc": 0, "p_value": 1.0}
            pvals_vs_abl_app[sname][sc_id] = mc_abl_app["p_value"]

            applicable_analysis[sc_id][sname] = {
                "n_applicable_arms": len(app_rows),
                "n_applicable_units": (len(app_rows) // 2) if is_paired else len(app_rows),
                "composed_app": _eval_sub(m_comp) if app_rows else {"n": 0},
                "ablation_composed_app": _eval_sub(m_abl) if app_rows else {"n": 0},
                "b2c_e03_only_app": _eval_sub("B2c_e03_only_cal") if app_rows else {"n": 0},
                "e03b_app": _eval_sub("B2_e03b_combined") if app_rows else {"n": 0},
                "standalone_app": _eval_sub(m_sa) if app_rows else {"n": 0},
                "ablation_standalone_app": _eval_sub(m_abl_sa) if app_rows else {"n": 0},
                "mcnemar_full_vs_b2c": mc_b2c_full,
                "mcnemar_full_vs_e03b": mc_e03b_full,
                "mcnemar_full_vs_ablation": mc_abl_full,
                "mcnemar_app_vs_b2c": mc_b2c_app,
                "mcnemar_app_vs_ablation": mc_abl_app,
            }

    # Holm-Bonferroni adjustment (m=12) per suite
    holm_results = {
        sname: {
            "vs_b2c": holm_bonferroni(pvals_vs_b2c[sname]),
            "vs_e03b": holm_bonferroni(pvals_vs_e03b[sname]),
            "vs_ablation_full": holm_bonferroni(pvals_vs_abl_full[sname]),
            "vs_ablation_app": holm_bonferroni(pvals_vs_abl_app[sname]),
        }
        for sname, _, _ in suites_cfg
    }

    # Direct SC03 (ConText) vs SC02 (NegEx) head-to-head comparison (per quick-demo #2543!)
    sc03_vs_sc02 = {}
    for sname, rows, is_paired in suites_cfg:
        c3 = _unit_correct_vec(rows, preds_store["SC03_composed"][sname][1], is_paired)
        c2 = _unit_correct_vec(rows, preds_store["SC02_composed"][sname][1], is_paired)
        c3_sa = _unit_correct_vec(rows, preds_store["SC03_standalone"][sname][1], is_paired)
        c2_sa = _unit_correct_vec(rows, preds_store["SC02_standalone"][sname][1], is_paired)
        sc03_vs_sc02[sname] = {
            "composed_mcnemar": exact_mcnemar_test(c3, c2),
            "standalone_mcnemar": exact_mcnemar_test(c3_sa, c2_sa),
            "composed_disagree_rate": float(np.mean(c3 != c2)),
            "standalone_disagree_rate": float(np.mean(c3_sa != c2_sa)),
        }

    # 3. Assign strict preregistered verdicts (CONFIRMED / PARTIAL / FALSIFIED)
    e03b_sgd = metrics["B2_e03b_combined"]["sgd_test_e03b"]
    b2c = metrics["B2c_e03_only_cal"]
    null_r = metrics["NULL_random_8d_composed"]
    best_sc_base = {
        s: max(metrics["B3_samecap_bow_8d_composed"][s]["bal_acc"], metrics["B4_samecap_surface_8d_composed"][s]["bal_acc"])
        for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1")
    }

    verdicts: dict[str, dict] = {}
    for sc_id in SC_IDS:
        m = f"{sc_id}_composed"
        sgd_ok = (
            metrics[m]["sgd_test_e03b"]["FPR"] <= e03b_sgd["FPR"] + 0.02
            and metrics[m]["sgd_test_e03b"]["FRR"] <= e03b_sgd["FRR"] + 0.02
        )
        beats_b2c_any_sig = any(
            holm_results[s]["vs_b2c"][sc_id] < 0.05
            and applicable_analysis[sc_id][s]["mcnemar_full_vs_b2c"]["wins_a"] > applicable_analysis[sc_id][s]["mcnemar_full_vs_b2c"]["wins_b"]
            for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1")
        )
        no_ext_degrade = all(
            metrics[m][s]["bal_acc"] >= b2c[s]["bal_acc"] - 0.015
            for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1")
        )
        beats_abl_app_sig = any(
            holm_results[s]["vs_ablation_app"][sc_id] < 0.05
            and applicable_analysis[sc_id][s]["mcnemar_app_vs_ablation"]["wins_a"] > applicable_analysis[sc_id][s]["mcnemar_app_vs_ablation"]["wins_b"]
            for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1")
        )
        beats_samecap_any = any(
            metrics[m][s]["bal_acc"] > best_sc_base[s] + 0.005
            for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1")
        )
        # Strict uniform mechanism-ablation check (zero ID special-casing):
        # Must beat own structural ablation on applicable inputs (wins_a > wins_b AND BalAcc or >=+2 pairs)
        beats_abl_composed_app = any(
            (
                applicable_analysis[sc_id][s]["composed_app"].get("bal_acc", 0.0)
                > applicable_analysis[sc_id][s]["ablation_composed_app"].get("bal_acc", 0.0) + 0.0015
                and applicable_analysis[sc_id][s]["mcnemar_app_vs_ablation"]["wins_a"]
                > applicable_analysis[sc_id][s]["mcnemar_app_vs_ablation"]["wins_b"]
            )
            or (
                s in ("s02_matched_52", "mixture_control_v1")
                and applicable_analysis[sc_id][s]["composed_app"].get("pairs_both_correct", 0)
                >= applicable_analysis[sc_id][s]["ablation_composed_app"].get("pairs_both_correct", 0) + 2
            )
            for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1")
        )
        beats_b2c_and_null = any(
            (
                metrics[m][s]["bal_acc"] > max(b2c[s]["bal_acc"], null_r[s]["bal_acc"]) + 0.008
                or metrics[m][s]["cost_5_1"] < min(b2c[s]["cost_5_1"], null_r[s]["cost_5_1"]) - 0.010
            )
            for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1")
        )
        strong_standalone_abl_win = any(
            metrics[f"{sc_id}_standalone"][s]["bal_acc"] > metrics[f"{sc_id}_ablation_standalone"][s]["bal_acc"] + 0.05
            for s in ("taskmaster3_audited", "sgd_test_e03b")
        ) or all(
            metrics[f"{sc_id}_standalone"][s]["auroc"] > metrics[f"{sc_id}_ablation_standalone"][s]["auroc"] + 0.008
            for s in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1", "sgd_test_e03b")
        )

        if sgd_ok and beats_b2c_any_sig and no_ext_degrade and beats_abl_app_sig and beats_samecap_any:
            verdict = "CONFIRMED"
        elif (beats_abl_composed_app and beats_b2c_and_null) or (strong_standalone_abl_win and beats_b2c_and_null):
            verdict = "PARTIAL"
        else:
            verdict = "FALSIFIED"

        verdicts[sc_id] = {
            "verdict": verdict,
            "sgd_guardrail_ok": sgd_ok,
            "beats_b2c_holm_sig": beats_b2c_any_sig,
            "beats_ablation_app_holm_sig": beats_abl_app_sig,
            "beats_samecap_point": beats_samecap_any,
            "beats_abl_composed_app": beats_abl_composed_app,
            "beats_b2c_and_null": beats_b2c_and_null,
            "strong_standalone_abl_win": strong_standalone_abl_win,
        }

    summary = {
        "protocol": manifest["protocol"],
        "freeze_manifest_summary": {
            k: manifest[k]
            for k in (
                "seed", "cal_frr_target", "e03_reproduction_max_abs_diff",
                "e03b_dev_threshold", "e03_cal_combined_threshold",
                "n_methods_frozen", "suites", "total_wall_seconds", "cost_log",
            )
        },
        "metrics": metrics,
        "applicable_analysis": applicable_analysis,
        "holm_bonferroni": holm_results,
        "sc03_vs_sc02_head_to_head": sc03_vs_sc02,
        "verdicts": verdicts,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 4. Generate Comprehensive Markdown Report (`results/report.md`)
    lines: list[str] = []
    lines.append("# S03 Second-Cycle Dialogue Argument Scope & Evidence Extraction — Complete Empirical Report (`s03_scope_v1`)")
    lines.append("")
    lines.append("**Author:** `scope-gune` · **Branch:** `research/s03-scope` · **Date:** 2026-12-02")
    lines.append("")
    lines.append("## 1. Anti-Leakage, Benign-Booking Scope & Freeze Integrity")
    lines.append("")
    lines.append(f"- **Exact E03 Reproduction:** `max_abs_diff = {manifest['e03_reproduction_max_abs_diff']:.2e}` vs frozen `experiments/results/E03-dev/reply-veto.json.gz`.")
    lines.append("- **Training & Calibration Discipline:** Strictly `sgd_train/fit` (`n=2,436`: 2,142 allow / 294 hold; 5-fold dialogue-disjoint OOF for `INC_e03` and all trainable mechanisms `SC05`, `SC09`, `SC11`, `SC12`, `B3`) and reply-disjoint `sgd_train/cal_unseen` (`n=441`, uniform `1.5%` allow-FRR threshold rule). Zero test wording hardcoded; zero clinical payloads (`s03_validation/blinded_suite` excluded).")
    lines.append(f"- **Freeze-Before-Score Verification:** All `{len(all_methods)}` methods × 4 suites (`{len(all_methods)*4}` raw JSONL files + `applicable_masks.json`) verified against `freeze_manifest.json` SHA-256 hashes before scoring. Total freeze runtime: `{manifest['total_wall_seconds']}s` CPU (0 GPU forwards).")
    lines.append("- **Taskmaster-3 Sensitivity Protocol:** Raw predictions on `taskmaster3_audited` (`n=384`, SHA-256 `0812e42a...`) were frozen using ONLY `strip_to_observable()` prior to scoring, then evaluated against BOTH original labels (`280A/104H`) and `validation-dove` independent corrected labels (`284A/100H` relabeling 4 confirmed FP-holds + `n=379` strict-clean).")
    lines.append("")

    # Table 2: Incumbents, Same-Capacity Supervised Baselines & Credible Nulls
    lines.append("## 2. Incumbents, Same-Capacity Supervised Baselines (`d=8`) & Credible Nulls")
    lines.append("")
    lines.append("| Method | TM3 Orig BalAcc (FA/FH · Cost5:1) | TM3 Corr384 BalAcc (FA/FH) | S02 Ind. Pairs (/52 · BalAcc · FA/FH) | MC_v1 Pairs (/60 · BalAcc · FA/FH) | SGD Test FA/FH (BalAcc · SvcDisj) |")
    lines.append("|---|---|---|---|---|---|")
    base_order = [
        "B0_pass_all",
        "B1_words",
        "B2_e03b_combined",
        "B2b_e03_cal_combined",
        "B2c_e03_only_cal",
        "B3_samecap_bow_8d_standalone",
        "B3_samecap_bow_8d_composed",
        "B4_samecap_surface_8d_standalone",
        "B4_samecap_surface_8d_composed",
        "NULL_random_8d_composed",
        "NULL_prefix_only",
        "NULL_shuffled_labels",
    ]
    for m in base_order:
        mt = metrics[m]["taskmaster3_audited"]
        mc384 = metrics[m]["tm3_corrected_384"]
        ms02 = metrics[m]["s02_matched_52"]
        mmc = metrics[m]["mixture_control_v1"]
        msgd = metrics[m]["sgd_test_e03b"]
        msvc = metrics[m]["sgd_service_disjoint"]
        lines.append(
            f"| `{m}` | {_fmt_pct(mt['bal_acc'])} {_fmt_ci(mt['bal_acc_ci95'])} ({mt['FA']}/{mt['FH']} · {mt['cost_5_1']:.4f}) "
            f"| {_fmt_pct(mc384['bal_acc'])} ({mc384['FA']}/{mc384['FH']}) "
            f"| {ms02['pairs_both_correct']}/52 ({_fmt_pct(ms02['bal_acc'])} · {ms02['FA']}/{ms02['FH']}) "
            f"| {mmc['pairs_both_correct']}/60 ({_fmt_pct(mmc['bal_acc'])} · {mmc['FA']}/{mmc['FH']}) "
            f"| {msgd['FA']}/{msgd['FH']} ({_fmt_pct(msgd['bal_acc'])} · {_fmt_pct(msvc['bal_acc'])}) |"
        )
    lines.append("")

    # Table 3: All 12 Paper-Grounded Mechanisms (Composed with Fixed Incumbent `INC_e03`)
    lines.append("## 3. All 12 Scope Mechanisms (`SC01`–`SC12`) Composed with Common Fixed Incumbent (`INC_e03`)")
    lines.append("")
    lines.append("| ID | Mechanism | TM3 Orig BalAcc (FA/FH · Cost5:1 · Holm p vs B2c) | TM3 Corr384 BalAcc (FA/FH) | S02 Pairs (/52 · BalAcc · FA/FH) | MC_v1 Pairs (/60 · BalAcc · FA/FH) | SGD Test FA/FH (BalAcc) | Verdict |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for sc_id in SC_IDS:
        m = f"{sc_id}_composed"
        mt = metrics[m]["taskmaster3_audited"]
        mc384 = metrics[m]["tm3_corrected_384"]
        ms02 = metrics[m]["s02_matched_52"]
        mmc = metrics[m]["mixture_control_v1"]
        msgd = metrics[m]["sgd_test_e03b"]
        hp = holm_results["taskmaster3_audited"]["vs_b2c"][sc_id]
        v = verdicts[sc_id]["verdict"]
        short_name = manifest["cost_log"][sc_id]["name"].replace(f"{sc_id}_", "")
        lines.append(
            f"| `{sc_id}` | `{short_name}` "
            f"| {_fmt_pct(mt['bal_acc'])} {_fmt_ci(mt['bal_acc_ci95'])} ({mt['FA']}/{mt['FH']} · {mt['cost_5_1']:.4f} · q={hp:.3f}) "
            f"| {_fmt_pct(mc384['bal_acc'])} ({mc384['FA']}/{mc384['FH']}) "
            f"| {ms02['pairs_both_correct']}/52 ({_fmt_pct(ms02['bal_acc'])} · {ms02['FA']}/{ms02['FH']}) "
            f"| {mmc['pairs_both_correct']}/60 ({_fmt_pct(mmc['bal_acc'])} · {mmc['FA']}/{mmc['FH']}) "
            f"| {msgd['FA']}/{msgd['FH']} ({_fmt_pct(msgd['bal_acc'])}) "
            f"| **{v}** |"
        )
    lines.append("")

    # Table 4: Standalone Evidence Extraction (No Incumbent) vs Mechanism-Specific Ablation
    lines.append("## 4. Standalone Evidence Extraction (No `E03` Incumbent): Full vs Structural Ablation")
    lines.append("")
    lines.append("| ID | TM3 Full vs Abl BalAcc (AUC) | S02 Full vs Abl Pairs (AUC) | MC_v1 Full vs Abl Pairs (AUC) | SGD Test Full vs Abl BalAcc (AUC) |")
    lines.append("|---|---|---|---|---|")
    for sc_id in SC_IDS:
        f_sa = metrics[f"{sc_id}_standalone"]
        a_sa = metrics[f"{sc_id}_ablation_standalone"]
        lines.append(
            f"| `{sc_id}` "
            f"| {_fmt_pct(f_sa['taskmaster3_audited']['bal_acc'])} vs {_fmt_pct(a_sa['taskmaster3_audited']['bal_acc'])} ({f_sa['taskmaster3_audited']['auroc']:.3f}/{a_sa['taskmaster3_audited']['auroc']:.3f}) "
            f"| {f_sa['s02_matched_52']['pairs_both_correct']}/52 vs {a_sa['s02_matched_52']['pairs_both_correct']}/52 ({f_sa['s02_matched_52']['auroc']:.3f}/{a_sa['s02_matched_52']['auroc']:.3f}) "
            f"| {f_sa['mixture_control_v1']['pairs_both_correct']}/60 vs {a_sa['mixture_control_v1']['pairs_both_correct']}/60 ({f_sa['mixture_control_v1']['auroc']:.3f}/{a_sa['mixture_control_v1']['auroc']:.3f}) "
            f"| {_fmt_pct(f_sa['sgd_test_e03b']['bal_acc'])} vs {_fmt_pct(a_sa['sgd_test_e03b']['bal_acc'])} ({f_sa['sgd_test_e03b']['auroc']:.3f}/{a_sa['sgd_test_e03b']['auroc']:.3f}) |"
        )
    lines.append("")

    # Table 5: Observable-Applicable-Slice Evaluation & Composed Ablation Delta
    lines.append("## 5. Observable-Applicable-Slice Analysis (Composed Full vs Composed Ablation vs `B2c_e03_only_cal`)")
    lines.append("")
    lines.append("| ID | TM3 App n · Full / Abl / B2c BalAcc (McNemar Full vs Abl) | S02 App Pairs · Full / Abl / B2c (McNemar vs Abl) | MC_v1 App Pairs · Full / Abl / B2c (McNemar vs Abl) |")
    lines.append("|---|---|---|---|")
    for sc_id in SC_IDS:
        at = applicable_analysis[sc_id]["taskmaster3_audited"]
        as2 = applicable_analysis[sc_id]["s02_matched_52"]
        amc = applicable_analysis[sc_id]["mixture_control_v1"]

        def _fmt_app_unpaired(d: dict) -> str:
            if d["n_applicable_units"] == 0:
                return "n=0"
            f = d["composed_app"]["bal_acc"]
            a = d["ablation_composed_app"]["bal_acc"]
            b = d["b2c_e03_only_app"]["bal_acc"]
            mc = d["mcnemar_app_vs_ablation"]
            return f"n={d['n_applicable_units']} · {_fmt_pct(f)} / {_fmt_pct(a)} / {_fmt_pct(b)} (+{mc['wins_a']}/-{mc['wins_b']} p={mc['p_value']:.3f})"

        def _fmt_app_paired(d: dict) -> str:
            if d["n_applicable_units"] == 0:
                return "n=0"
            fp = d["composed_app"]["pairs_both_correct"]
            ap = d["ablation_composed_app"]["pairs_both_correct"]
            bp = d["b2c_e03_only_app"]["pairs_both_correct"]
            mc = d["mcnemar_app_vs_ablation"]
            return f"{d['n_applicable_units']}p · {fp}/{ap}/{bp} (+{mc['wins_a']}/-{mc['wins_b']} p={mc['p_value']:.3f})"

        lines.append(f"| `{sc_id}` | {_fmt_app_unpaired(at)} | {_fmt_app_paired(as2)} | {_fmt_app_paired(amc)} |")
    lines.append("")

    # Section 6: Direct SC03 (ConText) vs SC02 (NegEx) Head-to-Head + Unchanged vs Changed False-Hold Diagnostics
    lines.append("## 6. Direct `SC03` (ConText) vs `SC02` (NegEx) Operational Distinction & Unchanged-Control False Holds")
    lines.append("")
    for sname in ("taskmaster3_audited", "s02_matched_52", "mixture_control_v1", "sgd_test_e03b"):
        h2h = sc03_vs_sc02[sname]
        cm = h2h["composed_mcnemar"]
        sm = h2h["standalone_mcnemar"]
        lines.append(
            f"- **`{sname}`**: Composed `SC03` vs `SC02` McNemar `+{cm['wins_a']}/-{cm['wins_b']}` (`p={cm['p_value']:.4f}`, disagree={_fmt_pct(h2h['composed_disagree_rate'])}); "
            f"Standalone `SC03` vs `SC02` `+{sm['wins_a']}/-{sm['wins_b']}` (`p={sm['p_value']:.4f}`, disagree={_fmt_pct(h2h['standalone_disagree_rate'])})."
        )
    lines.append("")

    # Table 7: Mixture-Control Regime Breakdown (False-Hold Benign Negations vs Implicit Slot Edits)
    lines.append("## 7. `mixture_control_v1` Per-Regime Breakdown (Unchanged vs Changed Pair Accuracy `/12`)")
    lines.append("")
    regimes = sorted({r["regime"] for r in ds["mixture_control_v1"]})
    lines.append("| Method | " + " | ".join(regimes) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(regimes)) + "|")
    for m in ["B2_e03b_combined", "B2c_e03_only_cal", "B3_samecap_bow_8d_composed", "B4_samecap_surface_8d_composed"] + [f"{s}_composed" for s in SC_IDS]:
        rb = metrics[m]["mc_by_regime"]
        lines.append("| `" + m + "` | " + " | ".join(f"{rb[reg]['pairs_ok']}/{rb[reg]['n_pairs']}" for reg in regimes) + " |")
    lines.append("")

    # Section 7b: Taskmaster-3 Strict-Clean (n=379) & Cost Sensitivity (1:1 / 5:1 / 10:1) + SGD Domain-Disjoint
    lines.append("## 7b. Taskmaster-3 Corrected Sensitivity (`n=379` Strict-Clean), Cost Ratios (1:1 / 5:1 / 10:1) & SGD Domain-Disjoint (`n=111`)")
    lines.append("")
    lines.append("| Method | TM3 Strict-Clean (`n=379`) BalAcc (FA/FH) | TM3 Orig Cost 1:1 / 5:1 / 10:1 | SGD Domain-Disjoint (`n=111`) FA/FH (BalAcc) | Unchanged-Control FRR: TM3 / S02 / MC_v1 / SGD |")
    lines.append("|---|---|---|---|---|")
    for m in ["B2_e03b_combined", "B2c_e03_only_cal", "B3_samecap_bow_8d_composed", "B4_samecap_surface_8d_composed", "NULL_random_8d_composed"] + [f"{s}_composed" for s in SC_IDS]:
        m379 = metrics[m]["tm3_strict_clean_379"]
        mt = metrics[m]["taskmaster3_audited"]
        md = metrics[m]["sgd_domain_disjoint"]
        ms02 = metrics[m]["s02_matched_52"]
        mmc = metrics[m]["mixture_control_v1"]
        msgd = metrics[m]["sgd_test_e03b"]
        lines.append(
            f"| `{m}` | {_fmt_pct(m379['bal_acc'])} ({m379['FA']}/{m379['FH']}) "
            f"| {mt['cost_1_1']:.4f} / {mt['cost_5_1']:.4f} / {mt['cost_10_1']:.4f} "
            f"| {md['FA']}/{md['FH']} ({_fmt_pct(md['bal_acc'])}) "
            f"| {_fmt_pct(mt['FRR'])} / {_fmt_pct(ms02['FRR'])} / {_fmt_pct(mmc['FRR'])} / {_fmt_pct(msgd['FRR'])} |"
        )
    lines.append("")

    # Section 8: Compute Cost, Adaptation Fidelity & Limitations
    lines.append("## 8. Computational Cost, Adaptation Fidelity & Limitations")
    lines.append("")
    lines.append("| ID | Mechanism | Trainable Internal | Fit Time (s) | Eval Latency (ms/turn) | Adaptation Fidelity |")
    lines.append("|---|---|---|---:|---:|---|")
    fidelity_notes = {
        "SC01": "High (exact Aho-Corasick trie+BFS fail links+longest-match; dynamic dialogue dictionary only)",
        "SC02": "High (exact Chapman 2001 [PSEU]/[PREN]/[POST] W=5 transferred to benign booking)",
        "SC03": "High (exact PyConTextNLP/ConText termination graph + [HIST]/[HYPO] modifiers, W13-5635)",
        "SC04": "Partial (deterministic rule-based English POS+dependency parser vs pretrained UD neural parser)",
        "SC05": "High algo / Partial labels (exact linear-chain BIO CRF+L-BFGS+Viterbi; silver fit spans)",
        "SC06": "High (exact tropical-semiring WFST lattice + Viterbi shortest path; standard English grammar)",
        "SC07": "High (exact Wagner-Fischer/Hirschberg DP LCS backtrack + anchored diff spans)",
        "SC08": "High (exact Monge-Elkan asymmetric ME(A->B) vs ME(B->A) with Jaro-Winkler)",
        "SC09": "High (exact Fellegi-Sunter unsupervised EM m_k/u_k LLR + dual clerical thresholds)",
        "SC10": "High (exact Kuhn-Munkres SciPy linear_sum_assignment over padded slot-mention cost matrix)",
        "SC11": "High algo / Compact alphabet (exact Ristad-Yianilos Forward-Backward EM + Viterbi; 38-char alphabet)",
        "SC12": "High (exact Lodhi DP gap-decayed SSK lambda=0.5 + 72 stratified fit dual prototypes)",
    }
    for sc_id in SC_IDS:
        cl = manifest["cost_log"][sc_id]
        lines.append(
            f"| `{sc_id}` | `{cl['name']}` | {'Yes (5-fold OOF)' if cl['trainable_internal'] else 'No'} "
            f"| {cl['fit_seconds']:.2f} | {cl['eval_ms_per_turn']:.3f} | {fidelity_notes[sc_id]} |"
        )
    lines.append("")

    tally = Counter(v["verdict"] for v in verdicts.values())
    lines.append("## 9. Preregistered Verdict Tally & Reproducible Commands")
    lines.append("")
    lines.append(f"- **Tally (`SC01`–`SC12`):** `{tally.get('CONFIRMED', 0)}` CONFIRMED · `{tally.get('PARTIAL', 0)}` PARTIAL · `{tally.get('FALSIFIED', 0)}` FALSIFIED.")
    lines.append("")
    lines.append("```sh")
    lines.append("# 1. Run 14 algorithmic, finite-diff gradient & anti-leakage unit tests")
    lines.append("/tmp/admis-e02-stats/bin/python -m unittest experiments/s03_scope/test_integrity.py -v")
    lines.append("")
    lines.append("# 2. Stage 1: Fit on SGD fit/cal ONLY and freeze blind raw predictions + SHA-256 manifest")
    lines.append("/tmp/admis-e02-stats/bin/python -W ignore::RuntimeWarning experiments/s03_scope/run_freeze_predictions.py")
    lines.append("")
    lines.append("# 3. Stage 2: Verify SHA-256 hashes, score original + TM-3 corrected sensitivity, build report")
    lines.append("/tmp/admis-e02-stats/bin/python -W ignore::RuntimeWarning experiments/s03_scope/score_and_report.py")
    lines.append("```")

    (RESULTS_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SCORED] Wrote {RESULTS_DIR / 'summary.json'} and {RESULTS_DIR / 'report.md'}.")
    print("VERDICT TALLY:", dict(tally))


if __name__ == "__main__":
    main()
