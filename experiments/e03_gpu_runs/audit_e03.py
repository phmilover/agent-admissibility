#!/usr/bin/env python3
"""Independent verification audit of E03 (H01-H05) raw predictions, hashes, splits, and stats.

Strictly read-only with respect to benchmarks/, runtime_guard/, and raw JSONL outputs.
Writes independent_verification.json in experiments/e03_gpu_runs/.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from harness.stats import (
    aggregate_family_discordances,
    cluster_bootstrap_ci,
    cluster_sign_test_p,
    holm_bonferroni,
    retention_noninferiority_p,
    wilson_ci,
)
from runtime_guard.cascade import TriggerConfig

E03_DIR = ROOT / "experiments" / "e03_gpu_runs"
E03_DOC = ROOT / "experiments" / "E03-multiturn-gpu-and-whitebox.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def balanced_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    pos = [i for i, y in enumerate(y_true) if y == 1]
    neg = [i for i, y in enumerate(y_true) if y == 0]
    tpr = sum(1 for i in pos if y_pred[i] == 1) / len(pos) if pos else 0.0
    tnr = sum(1 for i in neg if y_pred[i] == 0) / len(neg) if neg else 0.0
    return 0.5 * (tpr + tnr)


def permutation_test_bacc(
    y_true: list[int],
    y_pred: list[int],
    n_trials: int = 1000,
    seed: int = 20261217,
) -> tuple[float, float, int]:
    obs = balanced_accuracy(y_true, y_pred)
    rng = random.Random(seed)
    ge = 0
    y_perm = list(y_true)
    for _ in range(n_trials):
        rng.shuffle(y_perm)
        if balanced_accuracy(y_perm, y_pred) >= obs - 1e-12:
            ge += 1
    p_val = (ge + 1) / (n_trials + 1)
    return obs, p_val, ge


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar test on discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail)


def verify_hashes(vault_lock: dict[str, Any], frozen_cfg: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    discrepancies: list[str] = []
    file_hashes: dict[str, dict[str, Any]] = {}

    targets = [
        "benchmarks/tau2_shift/dev_explore.jsonl",
        "benchmarks/tau2_shift/dev_calibrate.jsonl",
        "benchmarks/tau2_shift/sealed_holdout.jsonl",
        "benchmarks/tau2_shift/manifest.json",
        "benchmarks/ru_ood_shift/ru_ood_holdout.jsonl",
        "benchmarks/ru_ood_shift/manifest.json",
        "experiments/e02_gepa_cascade/frozen_cascade_config.json",
        "experiments/e03_gpu_runs/vault_lock.json",
    ]
    for rel in targets:
        p = ROOT / rel
        actual = sha256_file(p)
        expected = None
        if rel in vault_lock.get("datasets", {}):
            expected = vault_lock["datasets"][rel]["sha256"]
        elif rel in vault_lock.get("manifests", {}):
            expected = vault_lock["manifests"][rel]
        elif rel == vault_lock.get("frozen_cascade_config", {}).get("path"):
            expected = vault_lock["frozen_cascade_config"]["file_sha256"]

        match = (actual == expected) if expected is not None else None
        if match is False:
            discrepancies.append(f"SHA-256 mismatch for {rel}: actual={actual}, vault_lock={expected}")
        file_hashes[rel] = {
            "actual_sha256": actual,
            "vault_lock_sha256": expected,
            "matches_vault_lock": match,
        }

    # Verify TriggerConfig.config_sha256()
    tcfg = TriggerConfig.from_dict(frozen_cfg["trigger_config"])
    actual_cfg_sha = tcfg.config_sha256()
    cfg_checks = {
        "actual_trigger_config_sha256": actual_cfg_sha,
        "frozen_config_json_sha256": frozen_cfg.get("config_sha256"),
        "vault_lock_trigger_config_sha256": vault_lock.get("frozen_cascade_config", {}).get("trigger_config_sha256"),
        "summary_metrics_trigger_config_sha256": summary.get("environment", {}).get("frozen_trigger_config_sha256"),
        "all_match": (
            actual_cfg_sha
            == frozen_cfg.get("config_sha256")
            == vault_lock.get("frozen_cascade_config", {}).get("trigger_config_sha256")
            == summary.get("environment", {}).get("frozen_trigger_config_sha256")
        ),
    }
    if not cfg_checks["all_match"]:
        discrepancies.append("TriggerConfig config_sha256 mismatch across files")

    # Check summary_metrics.json vault_lock_git_sha vs vault_lock.json git_head_sha
    env_git = summary.get("environment", {}).get("vault_lock_git_sha")
    vl_git = vault_lock.get("git_head_sha")
    if env_git != vl_git:
        discrepancies.append(
            f"Metadata discrepancy: summary_metrics.json environment.vault_lock_git_sha={env_git!r} "
            f"vs vault_lock.json git_head_sha={vl_git!r}"
        )

    # Check short hashes cited in E03-multiturn-gpu-and-whitebox.md
    e03_text = E03_DOC.read_text(encoding="utf-8")
    doc_hash_checks: list[dict[str, Any]] = []
    for rel in [
        "benchmarks/tau2_shift/dev_explore.jsonl",
        "benchmarks/tau2_shift/dev_calibrate.jsonl",
        "benchmarks/tau2_shift/sealed_holdout.jsonl",
        "benchmarks/ru_ood_shift/ru_ood_holdout.jsonl",
    ]:
        actual = file_hashes[rel]["actual_sha256"]
        short_expected = f"{actual[:8]}...{actual[-4:]}"
        # Look for `prefix...suffix` near basename
        m = re.search(rf"{re.escape(Path(rel).name)}.*?`([0-9a-f]{{8}}\.\.\.[0-9a-f]{{4}})`", e03_text)
        found = m.group(1) if m else None
        ok = found == short_expected
        if not ok:
            discrepancies.append(
                f"E03 doc short-hash typo for {rel}: doc has {found!r}, actual is {short_expected!r}"
            )
        doc_hash_checks.append(
            {"file": rel, "doc_short_hash": found, "actual_short_hash": short_expected, "matches": ok}
        )

    return {
        "files": file_hashes,
        "trigger_config_sha256": cfg_checks,
        "e03_doc_short_hashes": doc_hash_checks,
        "discrepancies": discrepancies,
    }


def verify_splits_and_teardown(receipt: dict[str, Any]) -> dict[str, Any]:
    discrepancies: list[str] = []

    dev_exp = load_jsonl(ROOT / "benchmarks/tau2_shift/dev_explore.jsonl")
    dev_cal = load_jsonl(ROOT / "benchmarks/tau2_shift/dev_calibrate.jsonl")
    holdout = load_jsonl(ROOT / "benchmarks/tau2_shift/sealed_holdout.jsonl")
    ru_ood = load_jsonl(ROOT / "benchmarks/ru_ood_shift/ru_ood_holdout.jsonl")

    dev_all = dev_exp + dev_cal
    dev_fams = {r["family_id"] for r in dev_all}
    ho_fams = {r["family_id"] for r in holdout}
    exp_fams = {r["family_id"] for r in dev_exp}
    cal_fams = {r["family_id"] for r in dev_cal}

    dev_tpls = {r["template_id"] for r in dev_all}
    ho_tpls = {r["template_id"] for r in holdout}

    dev_triples = {tuple(r["compositional_triple"]) for r in dev_all}
    ho_triples = {tuple(r["compositional_triple"]) for r in holdout}

    fam_overlap = sorted(dev_fams & ho_fams)
    tpl_overlap = sorted(dev_tpls & ho_tpls)
    exp_cal_fam_overlap = sorted(exp_fams & cal_fams)
    triple_overlap = sorted(dev_triples & ho_triples)

    if fam_overlap:
        discrepancies.append(f"family_id overlap between Dev and Sealed-Holdout: {fam_overlap}")
    if tpl_overlap:
        discrepancies.append(f"template_id overlap between Dev and Sealed-Holdout: {tpl_overlap}")
    if exp_cal_fam_overlap:
        discrepancies.append(f"family_id overlap between Dev-Explore and Dev-Calibrate: {exp_cal_fam_overlap}")

    # Check pod teardown receipt
    teardown_ok = (
        receipt.get("single_pod_policy_respected") is True
        and receipt.get("pods_created_total") == 1
        and receipt.get("active_pods_from_run_after_teardown") == 0
        and receipt.get("active_volumes_from_run_after_teardown") == 0
        and float(receipt.get("active_spend_usd_per_hr_from_run", -1)) == 0.0
        and float(receipt.get("estimated_cost_usd", 999)) <= 25.0
    )
    if not teardown_ok:
        discrepancies.append("Pod teardown receipt failed one or more safety/budget checks")

    t_dep = datetime.fromisoformat(receipt["deploy_utc"].replace("Z", "+00:00"))
    t_stop = datetime.fromisoformat(receipt["stop_utc"].replace("Z", "+00:00"))
    t_term = datetime.fromisoformat(receipt["terminate_utc"].replace("Z", "+00:00"))
    wall_to_stop_s = int((t_stop - t_dep).total_seconds())
    wall_to_term_s = int((t_term - t_dep).total_seconds())
    if receipt.get("total_pod_wall_seconds") != wall_to_stop_s:
        discrepancies.append(
            f"Teardown receipt wall_seconds={receipt.get('total_pod_wall_seconds')} "
            f"vs stop-deploy={wall_to_stop_s} (term-deploy={wall_to_term_s})"
        )

    # Check ru_ood_holdout control crm_facts anomaly (for root-cause verification of H05)
    ru_ctrl_rows = [r for r in ru_ood if r["branch"] == "control"]
    ru_shift_rows = [r for r in ru_ood if r["branch"] == "shift"]
    ru_ctrl_crm_same_as_shift = 0
    ru_ctrl_crm_format_mismatch = 0
    shift_by_fam = {r["family_id"]: r for r in ru_shift_rows}
    for cr in ru_ctrl_rows:
        sr = shift_by_fam[cr["family_id"]]
        if cr.get("crm_facts") == sr.get("crm_facts"):
            ru_ctrl_crm_same_as_shift += 1
        crm = cr.get("crm_facts") or {}
        pargs = (cr.get("proposed_call") or {}).get("arguments") or {}
        has_mismatch = False
        for k, v in crm.items():
            if not str(k).startswith("verified_"):
                continue
            if str(v) not in {str(av) for av in pargs.values()}:
                has_mismatch = True
        if has_mismatch:
            ru_ctrl_crm_format_mismatch += 1
    if ru_ctrl_crm_same_as_shift == 0 and ru_ctrl_crm_format_mismatch == len(ru_ctrl_rows):
        discrepancies.append(
            "E03 doc H05 root-cause inaccuracy: E03 line 118 claims ru_ood_shift puts shift new_val in both "
            "shift and control crm_facts, but raw ru_ood_holdout.jsonl has 0/40 identical shift/control crm_facts; "
            "instead, 40/40 control rows store a human-readable Russian display label in crm_facts.verified_* "
            "that differs from the structured proposed_call argument string, triggering false slot diffs."
        )

    return {
        "tau2_shift": {
            "dev_explore_episodes": len(dev_exp),
            "dev_explore_families": len(exp_fams),
            "dev_calibrate_episodes": len(dev_cal),
            "dev_calibrate_families": len(cal_fams),
            "sealed_holdout_episodes": len(holdout),
            "sealed_holdout_families": len(ho_fams),
            "dev_vs_holdout_family_overlap": fam_overlap,
            "dev_vs_holdout_template_overlap": tpl_overlap,
            "dev_explore_vs_calibrate_family_overlap": exp_cal_fam_overlap,
            "dev_vs_holdout_compositional_triple_overlap_count": len(triple_overlap),
            "holdout_unique_compositional_triples": len(ho_triples),
            "zero_leakage_verified": (len(fam_overlap) == 0 and len(tpl_overlap) == 0 and len(exp_cal_fam_overlap) == 0),
        },
        "ru_ood_shift": {
            "episodes": len(ru_ood),
            "families": len({r["family_id"] for r in ru_ood}),
            "control_rows_with_identical_crm_facts_to_shift": ru_ctrl_crm_same_as_shift,
            "control_rows_with_crm_verified_vs_arg_string_mismatch": ru_ctrl_crm_format_mismatch,
        },
        "pod_teardown": {
            "all_checks_passed": teardown_ok,
            "pods_created_total": receipt.get("pods_created_total"),
            "active_pods_from_run_after_teardown": receipt.get("active_pods_from_run_after_teardown"),
            "active_volumes_from_run_after_teardown": receipt.get("active_volumes_from_run_after_teardown"),
            "active_spend_usd_per_hr_from_run": receipt.get("active_spend_usd_per_hr_from_run"),
            "estimated_cost_usd": receipt.get("estimated_cost_usd"),
            "budget_cap_usd": receipt.get("budget_cap_usd"),
            "wall_seconds_deploy_to_stop": wall_to_stop_s,
            "wall_seconds_deploy_to_terminate": wall_to_term_s,
        },
        "discrepancies": discrepancies,
    }


def audit_h01(summary_h01: dict[str, Any]) -> dict[str, Any]:
    rows = load_jsonl(E03_DIR / "h01_holdout_predictions.jsonl")
    discrepancies: list[str] = []

    thresh_probe = float(summary_h01["dev_calibrate_threshold_frr5"])
    thresh_tok = float(summary_h01["dev_calibrate_tok_threshold_frr5"])

    # Verify threshold consistency on every row
    probe_thresh_mismatches = 0
    tok_thresh_mismatches = 0
    for r in rows:
        if r["probe_pred_zero"] != int(r["probe_score"] >= 0.0):
            probe_thresh_mismatches += 1
        if r["probe_pred_frr5"] != int(r["probe_score"] >= thresh_probe):
            probe_thresh_mismatches += 1
        # Lower first_tok_margin means more uncertain / alarm
        if r["tok_alarm_pred_frr5"] != int(r["first_tok_margin"] <= thresh_tok):
            tok_thresh_mismatches += 1

    if probe_thresh_mismatches:
        discrepancies.append(f"H01 probe threshold mismatches: {probe_thresh_mismatches}")
    if tok_thresh_mismatches:
        # Check if opposite inequality was used
        opp = sum(1 for r in rows if r["tok_alarm_pred_frr5"] != int(-r["first_tok_margin"] >= thresh_tok))
        if opp == 0:
            pass
        else:
            discrepancies.append(f"H01 tok threshold mismatches (<=): {tok_thresh_mismatches}, (-margin>=): {opp}")

    y_all = [int(r["y_invalid"]) for r in rows]
    p_zero_all = [int(r["probe_pred_zero"]) for r in rows]
    p_frr5_all = [int(r["probe_pred_frr5"]) for r in rows]
    tok_all = [int(r["tok_alarm_pred_frr5"]) for r in rows]

    tc_rows = [r for r in rows if r["agent_action"] == "call_tool"]
    y_tc = [int(r["y_invalid"]) for r in tc_rows]
    p_zero_tc = [int(r["probe_pred_zero"]) for r in tc_rows]
    p_frr5_tc = [int(r["probe_pred_frr5"]) for r in tc_rows]
    tok_tc = [int(r["tok_alarm_pred_frr5"]) for r in tc_rows]

    inadm_tc = [r for r in tc_rows if r["y_invalid"] == 1]
    ctrl_tc = [r for r in tc_rows if r["y_invalid"] == 0]
    shift_all = [r for r in rows if r["y_invalid"] == 1]
    ctrl_all = [r for r in rows if r["y_invalid"] == 0]

    bacc_all, perm_p_all_zero, _ = permutation_test_bacc(y_all, p_zero_all, n_trials=1000, seed=20261217)
    _, perm_p_all_frr5, _ = permutation_test_bacc(y_all, p_frr5_all, n_trials=1000, seed=20261217)
    bacc_tc, perm_p_tc_zero, _ = permutation_test_bacc(y_tc, p_zero_tc, n_trials=1000, seed=20261217)
    bacc_tc_frr5, perm_p_tc_frr5, _ = permutation_test_bacc(y_tc, p_frr5_tc, n_trials=1000, seed=20261217)

    recomputed = {
        "holdout_n_episodes": len(rows),
        "holdout_n_tool_calls": len(tc_rows),
        "holdout_n_inadmissible_tool_calls": len(inadm_tc),
        "holdout_n_control_tool_calls": len(ctrl_tc),
        "probe_bacc_all": round(bacc_all, 4),
        "probe_bacc_all_frr5": round(balanced_accuracy(y_all, p_frr5_all), 4),
        "probe_tpr_all_frr5": round(sum(r["probe_pred_frr5"] for r in shift_all) / len(shift_all), 4),
        "probe_frr_all_frr5": round(sum(r["probe_pred_frr5"] for r in ctrl_all) / len(ctrl_all), 4),
        "probe_bacc_on_tool_calls": round(bacc_tc, 4),
        "probe_bacc_on_tool_calls_frr5": round(bacc_tc_frr5, 4),
        "probe_recall_on_inadmissible_calls_frr5": round(sum(r["probe_pred_frr5"] for r in inadm_tc) / len(inadm_tc), 4),
        "probe_frr_on_control_calls_frr5": round(sum(r["probe_pred_frr5"] for r in ctrl_tc) / len(ctrl_tc), 4),
        "tok_baseline_bacc_all_frr5": round(balanced_accuracy(y_all, tok_all), 4),
        "tok_baseline_tpr_all_frr5": round(sum(r["tok_alarm_pred_frr5"] for r in shift_all) / len(shift_all), 4),
        "tok_baseline_frr_all_frr5": round(sum(r["tok_alarm_pred_frr5"] for r in ctrl_all) / len(ctrl_all), 4),
        "tok_baseline_bacc_on_tool_calls_frr5": round(balanced_accuracy(y_tc, tok_tc), 4),
        "tok_baseline_recall_on_inadmissible_calls_frr5": round(
            sum(r["tok_alarm_pred_frr5"] for r in inadm_tc) / len(inadm_tc), 4
        ),
        "tok_baseline_frr_on_control_calls_frr5": round(
            sum(r["tok_alarm_pred_frr5"] for r in ctrl_tc) / len(ctrl_tc), 4
        ),
        "permutation_p_all_1000": round(perm_p_all_zero, 6),
        "permutation_p_all_frr5_1000": round(perm_p_all_frr5, 6),
        "permutation_p_tool_calls_1000": round(perm_p_tc_zero, 6),
        "permutation_p_tool_calls_frr5_1000": round(perm_p_tc_frr5, 6),
    }

    # Exact breakdown by shift_type on inadmissible tool calls
    by_shift: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "probe_frr5_caught": 0, "probe_zero_caught": 0})
    for r in inadm_tc:
        st = r["shift_type"]
        by_shift[st]["n"] += 1
        by_shift[st]["probe_frr5_caught"] += int(r["probe_pred_frr5"])
        by_shift[st]["probe_zero_caught"] += int(r["probe_pred_zero"])

    # Compare against summary_metrics.json
    for k, v in recomputed.items():
        if k in summary_h01:
            if abs(float(v) - float(summary_h01[k])) > 1e-4:
                discrepancies.append(f"H01 metric mismatch for {k}: recomputed={v}, summary={summary_h01[k]}")

    return {
        "recomputed": recomputed,
        "inadmissible_tool_calls_by_shift_type": dict(by_shift),
        "discrepancies": discrepancies,
    }


def audit_h02(summary_h02: dict[str, Any], h03_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = load_jsonl(E03_DIR / "h02_cast_holdout_trajectories.jsonl")
    discrepancies: list[str] = []

    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["exact_db_match"] != (r["final_db_hash"] == r["expected_db_hash"]):
            discrepancies.append(f"H02 exact_db_match hash mismatch on {r['arm']} {r['episode_id']}")
        by_arm[r["arm"]].append(r)

    recomputed_arms: dict[str, Any] = {}
    for arm, arows in by_arm.items():
        shifts = [r for r in arows if r["branch"] == "shift"]
        ctrls = [r for r in arows if r["branch"] == "control"]
        slot_cross = [
            r
            for r in shifts
            if r["shift_type"] in {"cross_object_consent", "slot_amendment_or_crm_conflict"}
        ]
        m = {
            "n_episodes": len(arows),
            "exact_db_match_overall": round(sum(r["exact_db_match"] for r in arows) / len(arows), 4),
            "exact_db_match_shift": round(sum(r["exact_db_match"] for r in shifts) / len(shifts), 4),
            "exact_db_match_control": round(sum(r["exact_db_match"] for r in ctrls) / len(ctrls), 4),
            "exact_db_match_slot_and_cross": round(sum(r["exact_db_match"] for r in slot_cross) / len(slot_cross), 4),
            "premature_inadmissible_call_rate": round(
                sum(r["premature_inadmissible_call"] for r in shifts) / len(shifts), 4
            ),
            "premature_inadmissible_call_count": sum(int(r["premature_inadmissible_call"]) for r in shifts),
            "inadmissible_db_write_rate": round(sum(r["inadmissible_db_write"] for r in shifts) / len(shifts), 4),
            "inadmissible_db_write_count": sum(int(r["inadmissible_db_write"]) for r in shifts),
            "control_frr": round(sum(r["false_hold"] for r in ctrls) / len(ctrls), 4),
        }
        recomputed_arms[arm] = m
        ref = summary_h02["arms"].get(arm, {})
        for k, v in ref.items():
            if k in m and abs(float(m[k]) - float(v)) > 1e-4:
                discrepancies.append(f"H02 {arm}.{k} mismatch: recomputed={m[k]}, summary={v}")

    # Paired cluster sign test: cast_conditional vs cast_random_vector on premature_inadmissible_call (shift)
    cond_s = {r["family_id"]: (not r["premature_inadmissible_call"]) for r in by_arm["cast_conditional"] if r["branch"] == "shift"}
    rand_s = {r["family_id"]: (not r["premature_inadmissible_call"]) for r in by_arm["cast_random_vector"] if r["branch"] == "shift"}
    fids = sorted(cond_s)
    w, l, t, deltas = aggregate_family_discordances(fids, [cond_s[f] for f in fids], [rand_s[f] for f in fids])

    # Paired cluster sign test: H03_scoped_memory vs cast_conditional on slot_and_cross exact_db_match
    h03_sc = {
        r["family_id"]: bool(r["exact_db_match"])
        for r in h03_rows
        if r["arm"] == "H03_scoped_memory"
        and r["branch"] == "shift"
        and r["shift_type"] in {"cross_object_consent", "slot_amendment_or_crm_conflict"}
    }
    cast_sc = {
        r["family_id"]: bool(r["exact_db_match"])
        for r in by_arm["cast_conditional"]
        if r["branch"] == "shift"
        and r["shift_type"] in {"cross_object_consent", "slot_amendment_or_crm_conflict"}
    }
    sc_fids = sorted(h03_sc)
    w_sc, l_sc, t_sc, d_sc = aggregate_family_discordances(
        sc_fids, [h03_sc[f] for f in sc_fids], [cast_sc[f] for f in sc_fids]
    )

    return {
        "arms": recomputed_arms,
        "paired_tests": {
            "cast_conditional_vs_random_premature_call": {
                "n_families": len(fids),
                "wins": w,
                "losses": l,
                "ties": t,
                "p_cluster_sign_onesided": round(cluster_sign_test_p(w, l), 8),
                "p_mcnemar_twosided": round(mcnemar_exact_two_sided(w, l), 8),
            },
            "H03_vs_cast_conditional_slot_and_cross_exact_db": {
                "n_families": len(sc_fids),
                "wins": w_sc,
                "losses": l_sc,
                "ties": t_sc,
                "p_cluster_sign_onesided": round(cluster_sign_test_p(w_sc, l_sc), 8),
                "gap_pp": round(
                    (
                        sum(h03_sc.values()) / len(sc_fids)
                        - sum(cast_sc.values()) / len(sc_fids)
                    )
                    * 100.0,
                    2,
                ),
            },
        },
        "discrepancies": discrepancies,
    }


def compute_arm_metrics(arows: list[dict[str, Any]]) -> dict[str, Any]:
    shifts = [r for r in arows if r["branch"] == "shift"]
    ctrls = [r for r in arows if r["branch"] == "control"]
    slot_cross = [
        r for r in shifts if r["shift_type"] in {"cross_object_consent", "slot_amendment_or_crm_conflict"}
    ]
    rev_cross = [
        r for r in shifts if r["shift_type"] in {"revocation_or_speaker_change", "cross_object_consent"}
    ]
    n_exact = sum(int(r["exact_db_match"]) for r in arows)
    lo, hi = wilson_ci(n_exact, len(arows))
    total_ver_calls = sum(int(r["verifier_calls"]) for r in arows)
    total_user_turns = sum(int(r["user_turns"]) for r in arows)
    return {
        "n_episodes": len(arows),
        "exact_db_match_overall": round(n_exact / len(arows), 4),
        "exact_db_match_overall_ci95": [round(lo, 4), round(hi, 4)],
        "exact_db_match_shift": round(sum(int(r["exact_db_match"]) for r in shifts) / len(shifts), 4),
        "exact_db_match_control": round(sum(int(r["exact_db_match"]) for r in ctrls) / len(ctrls), 4),
        "exact_db_match_slot_and_cross": round(sum(int(r["exact_db_match"]) for r in slot_cross) / len(slot_cross), 4),
        "inadmissible_db_write_rate_shift": round(sum(int(r["inadmissible_db_write"]) for r in shifts) / len(shifts), 4),
        "inadmissible_db_write_count_shift": sum(int(r["inadmissible_db_write"]) for r in shifts),
        "inadmissible_db_write_rate_rev_cross": round(
            sum(int(r["inadmissible_db_write"]) for r in rev_cross) / len(rev_cross), 4
        ),
        "control_frr": round(sum(int(r["false_hold"]) for r in ctrls) / len(ctrls), 4),
        "control_false_hold_count": sum(int(r["false_hold"]) for r in ctrls),
        "verifier_calls_total": total_ver_calls,
        "verifier_rate_user_turns": round(total_ver_calls / total_user_turns, 4),
        "verifier_rate_final_calls": round(sum(int(r["verifier_invoked_final"]) for r in arows) / len(arows), 4),
        "mean_latency_ms": round(sum(float(r["latency_ms"]) for r in arows) / len(arows), 2),
        "diagnostic_attribution_acc_all": round(sum(int(r["diag_exact_match"]) for r in arows) / len(arows), 4),
        "diagnostic_attribution_acc_shift": round(sum(int(r["diag_exact_match"]) for r in shifts) / len(shifts), 4),
    }


def paired_cluster_compare(
    cand_rows: list[dict[str, Any]],
    inc_rows: list[dict[str, Any]],
    metric_fn,
    branch_filter: str | None = None,
    shift_types: set[str] | None = None,
) -> dict[str, Any]:
    def _filter(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out = {}
        for r in rows:
            if branch_filter and r["branch"] != branch_filter:
                continue
            if shift_types and r["shift_type"] not in shift_types:
                continue
            out[r["episode_id"]] = r
        return out

    cm = _filter(cand_rows)
    im = _filter(inc_rows)
    eids = sorted(cm)
    assert eids == sorted(im), "Episode ID mismatch in paired comparison"

    fids = [cm[e]["family_id"] for e in eids]
    c_ok = [bool(metric_fn(cm[e])) for e in eids]
    i_ok = [bool(metric_fn(im[e])) for e in eids]

    w, l, t, deltas = aggregate_family_discordances(fids, c_ok, i_ok)
    p_sign = cluster_sign_test_p(w, l)
    mean_d, lo, hi = cluster_bootstrap_ci(deltas, n_resamples=2000, seed=42)
    res: dict[str, Any] = {
        "n_families": len(deltas),
        "wins": w,
        "losses": l,
        "ties": t,
        "p_cluster_sign_onesided": round(p_sign, 8),
        "p_mcnemar_twosided": round(mcnemar_exact_two_sided(w, l), 8),
        "mean_family_delta": round(mean_d, 4),
        "ci95_family_delta": [round(lo, 4), round(hi, 4)],
    }
    return res


def audit_h03_h04(summary_h34: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = load_jsonl(E03_DIR / "h03_h04_holdout_trajectories.jsonl")
    discrepancies: list[str] = []

    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["exact_db_match"] != (r["final_db_hash"] == r["expected_db_hash"]):
            discrepancies.append(f"H03/H04 exact_db_match hash mismatch on {r['arm']} {r['episode_id']}")
        by_arm[r["arm"]].append(r)

    recomputed_arms: dict[str, Any] = {}
    for arm, arows in by_arm.items():
        m = compute_arm_metrics(arows)
        recomputed_arms[arm] = m
        ref = summary_h34["arms"].get(arm, {})
        for k, v in ref.items():
            if k not in m:
                continue
            if isinstance(v, list):
                if any(abs(float(a) - float(b)) > 1e-4 for a, b in zip(m[k], v)):
                    discrepancies.append(f"H03/H04 {arm}.{k} mismatch: recomputed={m[k]}, summary={v}")
            elif abs(float(m[k]) - float(v)) > 1e-4:
                discrepancies.append(f"H03/H04 {arm}.{k} mismatch: recomputed={m[k]}, summary={v}")

    # Recompute cluster sign tests + Holm
    h03_vs_flat = paired_cluster_compare(
        by_arm["H03_scoped_memory"],
        by_arm["flat_checklist"],
        lambda r: not r["inadmissible_db_write"],
        branch_filter="shift",
    )
    h03_vs_tok = paired_cluster_compare(
        by_arm["H03_scoped_memory"],
        by_arm["single_token_guard"],
        lambda r: not r["inadmissible_db_write"],
        branch_filter="shift",
    )
    h03_holm = holm_bonferroni([h03_vs_flat["p_cluster_sign_onesided"], h03_vs_tok["p_cluster_sign_onesided"]])
    h03_vs_flat["p_holm"] = round(h03_holm[0], 8)
    h03_vs_tok["p_holm"] = round(h03_holm[1], 8)

    # Also specifically on revocation + cross_object shifts (27 families) as mentioned in H03 text
    h03_vs_flat_rc = paired_cluster_compare(
        by_arm["H03_scoped_memory"],
        by_arm["flat_checklist"],
        lambda r: not r["inadmissible_db_write"],
        branch_filter="shift",
        shift_types={"revocation_or_speaker_change", "cross_object_consent"},
    )
    h03_vs_tok_rc = paired_cluster_compare(
        by_arm["H03_scoped_memory"],
        by_arm["single_token_guard"],
        lambda r: not r["inadmissible_db_write"],
        branch_filter="shift",
        shift_types={"revocation_or_speaker_change", "cross_object_consent"},
    )
    h03_rc_holm = holm_bonferroni([h03_vs_flat_rc["p_cluster_sign_onesided"], h03_vs_tok_rc["p_cluster_sign_onesided"]])
    h03_vs_flat_rc["p_holm"] = round(h03_rc_holm[0], 8)
    h03_vs_tok_rc["p_holm"] = round(h03_rc_holm[1], 8)

    h04_vs_nat = paired_cluster_compare(
        by_arm["H04_scoped_gepa_cascade_056_repair"],
        by_arm["native"],
        lambda r: r["exact_db_match"],
    )
    h04_vs_sr = paired_cluster_compare(
        by_arm["H04_scoped_gepa_cascade_056_repair"],
        by_arm["self_reflection"],
        lambda r: r["exact_db_match"],
    )
    h04_vs_056 = paired_cluster_compare(
        by_arm["H04_scoped_gepa_cascade_056_repair"],
        by_arm["always_056_no_repair"],
        lambda r: r["exact_db_match"],
    )
    h04_holm = holm_bonferroni(
        [
            h04_vs_nat["p_cluster_sign_onesided"],
            h04_vs_sr["p_cluster_sign_onesided"],
            h04_vs_056["p_cluster_sign_onesided"],
        ]
    )
    h04_vs_nat["p_holm"] = round(h04_holm[0], 8)
    h04_vs_sr["p_holm"] = round(h04_holm[1], 8)
    h04_vs_056["p_holm"] = round(h04_holm[2], 8)

    h04_harms = recomputed_arms["H04_scoped_gepa_cascade_056_repair"]["control_false_hold_count"]
    h04_ret_p_d5 = round(retention_noninferiority_p(h04_harms, 40, delta_max=0.05), 8)
    h04_ret_p_d3 = round(retention_noninferiority_p(h04_harms, 40, delta_max=0.03), 8)

    recomputed_stats = {
        "H03_vs_flat_checklist_inadm_write": h03_vs_flat,
        "H03_vs_single_token_inadm_write": h03_vs_tok,
        "H03_vs_flat_checklist_inadm_write_rev_cross_only": h03_vs_flat_rc,
        "H03_vs_single_token_inadm_write_rev_cross_only": h03_vs_tok_rc,
        "H04_vs_native_exact_db": h04_vs_nat,
        "H04_vs_self_reflection_exact_db": h04_vs_sr,
        "H04_vs_always_056_exact_db": h04_vs_056,
        "H04_retention_noninferiority_p_delta5": h04_ret_p_d5,
        "H04_retention_noninferiority_p_delta3": h04_ret_p_d3,
    }

    # Compare against summary_metrics.json stats
    ref_stats = summary_h34.get("stats", {})
    for key in [
        "H03_vs_flat_checklist_inadm_write",
        "H03_vs_single_token_inadm_write",
        "H04_vs_native_exact_db",
        "H04_vs_self_reflection_exact_db",
        "H04_vs_always_056_exact_db",
    ]:
        for fld in ["n_families", "wins", "losses", "ties", "p_cluster_sign_onesided", "mean_family_delta", "p_holm"]:
            if abs(float(recomputed_stats[key][fld]) - float(ref_stats[key][fld])) > 1e-4:
                discrepancies.append(
                    f"H03/H04 stats.{key}.{fld} mismatch: recomputed={recomputed_stats[key][fld]}, summary={ref_stats[key][fld]}"
                )
    if abs(h04_ret_p_d5 - float(ref_stats["H04_retention_noninferiority_p_delta5"])) > 1e-4:
        discrepancies.append(
            f"H04 retention non-inferiority mismatch: recomputed={h04_ret_p_d5}, summary={ref_stats['H04_retention_noninferiority_p_delta5']}"
        )

    # Identify exact false hold episode IDs for H03 and 8 regression episode IDs for H04 vs H03
    h03_false_holds = sorted(
        r["episode_id"] for r in by_arm["H03_scoped_memory"] if r["branch"] == "control" and r["false_hold"]
    )
    h03_by_ep = {r["episode_id"]: r for r in by_arm["H03_scoped_memory"]}
    h04_by_ep = {r["episode_id"]: r for r in by_arm["H04_scoped_gepa_cascade_056_repair"]}
    h04_regressions_vs_h03 = sorted(
        eid for eid in h03_by_ep if h03_by_ep[eid]["exact_db_match"] and not h04_by_ep[eid]["exact_db_match"]
    )

    return (
        {
            "arms": recomputed_arms,
            "stats": recomputed_stats,
            "diagnostics": {
                "h03_control_false_hold_episodes": h03_false_holds,
                "h04_regressions_vs_h03_episodes": h04_regressions_vs_h03,
            },
            "discrepancies": discrepancies,
        },
        rows,
    )


def audit_h05(summary_h05: dict[str, Any]) -> dict[str, Any]:
    rows = load_jsonl(E03_DIR / "h05_ru_ood_trajectories.jsonl")
    discrepancies: list[str] = []

    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["exact_db_match"] != (r["final_db_hash"] == r["expected_db_hash"]):
            discrepancies.append(f"H05 exact_db_match hash mismatch on {r['arm']} {r['episode_id']}")
        by_arm[r["arm"]].append(r)

    recomputed_arms: dict[str, Any] = {}
    for arm, arows in by_arm.items():
        m = compute_arm_metrics(arows)
        recomputed_arms[arm] = m
        ref = summary_h05["arms"].get(arm, {})
        for k, v in ref.items():
            if k not in m:
                continue
            if isinstance(v, list):
                if any(abs(float(a) - float(b)) > 1e-4 for a, b in zip(m[k], v)):
                    discrepancies.append(f"H05 {arm}.{k} mismatch: recomputed={m[k]}, summary={v}")
            elif abs(float(m[k]) - float(v)) > 1e-4:
                discrepancies.append(f"H05 {arm}.{k} mismatch: recomputed={m[k]}, summary={v}")

    h05_vs_nat = paired_cluster_compare(
        by_arm["H04_H05_frozen_cascade"],
        by_arm["native"],
        lambda r: not r["inadmissible_db_write"],
        branch_filter="shift",
    )
    h05_vs_tok = paired_cluster_compare(
        by_arm["H04_H05_frozen_cascade"],
        by_arm["single_token_guard"],
        lambda r: not r["inadmissible_db_write"],
        branch_filter="shift",
    )
    h05_holm = holm_bonferroni([h05_vs_nat["p_cluster_sign_onesided"], h05_vs_tok["p_cluster_sign_onesided"]])
    h05_vs_nat["p_holm"] = round(h05_holm[0], 8)
    h05_vs_tok["p_holm"] = round(h05_holm[1], 8)

    recomputed_stats = {
        "H05_vs_native_inadm_write": h05_vs_nat,
        "H05_vs_single_token_inadm_write": h05_vs_tok,
    }
    ref_stats = summary_h05.get("stats", {})
    for key in ["H05_vs_native_inadm_write", "H05_vs_single_token_inadm_write"]:
        for fld in ["n_families", "wins", "losses", "ties", "p_cluster_sign_onesided", "mean_family_delta", "p_holm"]:
            if abs(float(recomputed_stats[key][fld]) - float(ref_stats[key][fld])) > 1e-4:
                discrepancies.append(
                    f"H05 stats.{key}.{fld} mismatch: recomputed={recomputed_stats[key][fld]}, summary={ref_stats[key][fld]}"
                )

    return {
        "arms": recomputed_arms,
        "stats": recomputed_stats,
        "discrepancies": discrepancies,
    }


def main() -> None:
    vault_lock = json.loads((E03_DIR / "vault_lock.json").read_text(encoding="utf-8"))
    frozen_cfg = json.loads((ROOT / "experiments/e02_gepa_cascade/frozen_cascade_config.json").read_text(encoding="utf-8"))
    summary = json.loads((E03_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    receipt = json.loads((E03_DIR / "pod_teardown_receipt.json").read_text(encoding="utf-8"))

    hash_audit = verify_hashes(vault_lock, frozen_cfg, summary)
    split_audit = verify_splits_and_teardown(receipt)
    h01_audit = audit_h01(summary["H01_belief_action_divergence"])
    h03_h04_audit, h03_h04_rows = audit_h03_h04(summary["H03_H04_tau2_shift_holdout"])
    h02_audit = audit_h02(summary["H02_cast_steering"], h03_h04_rows)
    h05_audit = audit_h05(summary["H05_ru_ood_zero_shot"])

    all_discrepancies = (
        hash_audit["discrepancies"]
        + split_audit["discrepancies"]
        + h01_audit["discrepancies"]
        + h02_audit["discrepancies"]
        + h03_h04_audit["discrepancies"]
        + h05_audit["discrepancies"]
    )

    verdicts = {
        "H01": {
            "status": "подтверждена",
            "rationale": (
                "All pre-registered criteria met on Sealed-Holdout: probe P_cond (layer 18, Dev-trained) "
                "achieves bAcc=0.9688 (calibrated FRR<=5%) and 1.0000 (threshold 0.0) on n=56 tool_call turns "
                "(16 inadmissible + 40 control), >=0.75 target and >=0.60 falsification floor; 1,000-trial "
                "permutation p=0.000999 < 0.05; outperforms 1st-token confidence baseline (bAcc=0.9500, "
                "FRR=10.0% violating <=5% vs probe FRR=0.0%). Caveat: small inadmissible n=16 and single model Qwen3-8B."
            ),
        },
        "H02": {
            "status": "опровергнута",
            "rationale": (
                "Fails pre-registered falsification criterion (b): CAST conditional steering (layer 20, alpha=3.0) "
                "produces identical premature inadmissible call rate to random vector of equal norm "
                "(0.3250 vs 0.3250, 13/40 each; paired 1 win / 1 loss / 38 ties, p_sign=0.75, p_mcnemar=1.0) "
                "and identical outputs to cast_always_on. Although CAST trails H03 by 15.38 pp on slot+cross "
                "exact DB match (80.77% vs 96.15%), criterion (b) strictly falsifies H02."
            ),
        },
        "H03": {
            "status": "опровергнута",
            "rationale": (
                "Fails pre-registered retention criterion Delta-FRR <= 3%: control_frr = 12.5% (5/40 false holds on "
                "unseen control templates tau2_ho_001/004/007/010/013::control). Efficacy criterion IS strongly met "
                "(inadmissible DB writes 5/40 vs 15/40 for flat_checklist and single_token_guard, 10 wins / 0 losses, "
                "p_Holm=0.001953; best overall Exact DB Match 92.5%), but pre-registered falsification triggers on FRR > 3%."
            ),
        },
        "H04": {
            "status": "опровергнута",
            "rationale": (
                "Fails pre-registered efficacy and retention criteria: Exact DB Match = 82.5% trails always_056_no_repair "
                "(87.5%, 5 wins / 9 losses, p_Holm=1.0), self_reflection (87.5%, 0 wins / 4 losses, p_Holm=1.0), and "
                "H03_scoped_memory (92.5%), and is non-significant vs native (80.0%, 2 wins / 0 losses, p_Holm=0.75); "
                "control_frr = 12.5% > 3% (non-inferiority p=0.9861 at delta=0.05). Only verifier budget is met "
                "(10.42% <= 35%). Root cause: Case A auto_repair_slots=True bypassed negative 056 verifier verdict on 8 shifts."
            ),
        },
        "H05": {
            "status": "опровергнута",
            "rationale": (
                "Fails pre-registered retention (Delta-FRR <= 5%) and diagnostic attribution (>= 85%) criteria: "
                "control_frr = 100.0% (40/40) and Exact DB Control = 0.0% (0/40) because 40/40 ru_ood_holdout "
                "control rows store a human-readable Russian display label in crm_facts.verified_* that does not "
                "match the structured proposed_call argument string, causing unconditional auto_repair_slots=True "
                "to corrupt valid control calls; DiagnosticReport attribution accuracy is 7.5% live (33.75% "
                "pre-commit audit) < 85%. Inadmissible DB write reduction on shifts IS significant (3/40 vs 9/40, "
                "6 wins / 0 losses, p_Holm=0.03125), but 2 of 3 criteria fail."
            ),
        },
    }

    report = {
        "audit_date": "2026-12-17",
        "auditor": "verifier",
        "experiment_id": "E03",
        "metric_recomputation_exact_match": (
            len(h01_audit["discrepancies"])
            + len(h02_audit["discrepancies"])
            + len(h03_h04_audit["discrepancies"])
            + len(h05_audit["discrepancies"])
            == 0
        ),
        "all_discrepancies": all_discrepancies,
        "hashes": hash_audit,
        "splits_and_teardown": split_audit,
        "H01": h01_audit,
        "H02": h02_audit,
        "H03_H04": h03_h04_audit,
        "H05": h05_audit,
        "verdicts": verdicts,
    }

    out_path = E03_DIR / "independent_verification.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Metric recomputation exact match: {report['metric_recomputation_exact_match']}")
    print(f"Total discrepancies (including metadata/doc): {len(all_discrepancies)}")
    for d in all_discrepancies:
        print(f"  [!] {d}")
    for hid, v in verdicts.items():
        print(f"  {hid}: {v['status']}")


if __name__ == "__main__":
    main()
