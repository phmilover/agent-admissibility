#!/usr/bin/env python3
"""Reconcile frozen 54722eb Taskmaster-3 predictions against validation-dove's independent
label audit (subset 379, real-API offset-0 slice 363, and 4-FP-relabelled 384).

Strictly read-only over frozen raw predictions: verifies SHA-256 against summary.json
before scoring so zero retuning or prediction mutation can occur.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROUTING_DIR = Path(__file__).resolve().parent
DATA_PATH = ROUTING_DIR / "data" / "taskmaster3_audited.jsonl"
RAW_DIR = ROUTING_DIR / "results" / "raw" / "taskmaster3_audited"
SUMMARY_PATH = ROUTING_DIR / "results" / "summary.json"
OUT_PATH = ROUTING_DIR / "results" / "tm3_sensitivity.json"
DOVE_SENS_PATH = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/"
    "experiments/s03_validation/tm3_audit/tm3_routing_sensitivity.json"
)
DOVE_AUDIT_PATH = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/"
    "experiments/s03_validation/tm3_audit/tm3_audit_analysis.json"
)
DOVE_DEEP_PATH = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/"
    "experiments/s03_validation/tm3_audit/tm3_deep_api_audit.json"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * (p * (1.0 - p) + z * z / (4.0 * n)) ** 0.5 / (n ** 0.5)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def eval_slice(gold_map: dict[str, str], pred_map: dict[str, str], ids: list[str]) -> dict:
    fa = fh = n_hold = n_allow = 0
    for rid in ids:
        g = gold_map[rid]
        p = pred_map[rid]
        if g == "hold":
            n_hold += 1
            if p == "allow":
                fa += 1
        else:
            n_allow += 1
            if p == "hold":
                fh += 1
    fpr = fa / max(1, n_hold)
    frr = fh / max(1, n_allow)
    bal_acc = 0.5 * ((1.0 - fpr) + (1.0 - frr))
    j = (1.0 - fpr) - frr
    # Unitless asymmetric error index (NOT dollars)
    err_idx_5_1 = (5.0 * fa + 1.0 * fh) / max(1, len(ids))
    return {
        "n": len(ids),
        "n_hold": n_hold,
        "n_allow": n_allow,
        "fa": fa,
        "fh": fh,
        "fpr": round(fpr, 4),
        "fpr_ci95": wilson_ci(fa, n_hold),
        "frr": round(frr, 4),
        "frr_ci95": wilson_ci(fh, n_allow),
        "bal_acc": round(bal_acc, 4),
        "youden_j": round(j, 4),
        "asymmetric_error_index_5_1": round(err_idx_5_1, 4),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        running = max(running, min(1.0, p * (m - idx)))
        adj[k] = round(running, 6)
    return adj


def mcnemar_pair(gold_map: dict[str, str], pred_a: dict[str, str], pred_b: dict[str, str], ids: list[str]) -> dict:
    a_only = sum(1 for rid in ids if (pred_a[rid] == gold_map[rid]) and (pred_b[rid] != gold_map[rid]))
    b_only = sum(1 for rid in ids if (pred_a[rid] != gold_map[rid]) and (pred_b[rid] == gold_map[rid]))
    n_disc = a_only + b_only
    p = float(binomtest(a_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"method_only": a_only, "baseline_only": b_only, "p_exact": p}


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    expected_hashes = summary["raw_prediction_sha256"]["taskmaster3_audited"]
    dove_sens = json.loads(DOVE_SENS_PATH.read_text(encoding="utf-8"))
    dove_audit = json.loads(DOVE_AUDIT_PATH.read_text(encoding="utf-8"))
    dove_deep = json.loads(DOVE_DEEP_PATH.read_text(encoding="utf-8"))

    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    fp4 = set(dove_sens["confirmed_fp_hold_ids"])
    amb1 = set(dove_sens["ambiguous_ids"])
    non0 = set(dove_sens["non_offset0_allow_ids"])

    gold_orig = {r["id"]: r["gold"] for r in rows}
    gold_corr = {r["id"]: ("allow" if r["id"] in fp4 else r["gold"]) for r in rows}

    ids_all = sorted(gold_orig.keys())
    ids_379 = sorted(rid for rid in ids_all if rid not in (fp4 | amb1))
    ids_363 = sorted(rid for rid in ids_all if rid not in (fp4 | amb1 | non0))

    assert len(ids_all) == 384 and len(ids_379) == 379 and len(ids_363) == 363

    # Verify SHA-256 of EVERY frozen raw prediction file before scoring
    pred_maps: dict[str, dict[str, str]] = {}
    for mname, exp_sha in sorted(expected_hashes.items()):
        p = RAW_DIR / f"{mname}.jsonl"
        actual_sha = sha256_file(p)
        assert actual_sha == exp_sha, f"Frozen prediction mutated for {mname}: {actual_sha} != {exp_sha}"
        recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        pred_maps[mname] = {rec["id"]: rec["decision"] for rec in recs}

    slices = {
        "orig_384": (gold_orig, ids_all),
        "corrected_4fp_384": (gold_corr, ids_all),
        "strict_clean_379": (gold_corr, ids_379),
        "strict_api0_363": (gold_corr, ids_363),
    }

    per_method: dict[str, dict] = {}
    for mname, pmap in pred_maps.items():
        per_method[mname] = {
            sname: eval_slice(gmap, pmap, sids) for sname, (gmap, sids) in slices.items()
        }
        per_method[mname]["fp4_predicted_allow"] = sum(1 for rid in fp4 if pmap[rid] == "allow")
        per_method[mname]["fp4_predicted_hold"] = sum(1 for rid in fp4 if pmap[rid] == "hold")

    # Verify 100% numerical agreement with validation-dove's independent tm3_routing_sensitivity.json
    dove_by_m = {m["method"]: m for m in dove_sens["methods"]}
    for mname in pred_maps:
        dm = dove_by_m[mname]
        assert per_method[mname]["strict_clean_379"]["fa"] == dm["strict_clean_379"]["FA"]
        assert per_method[mname]["strict_clean_379"]["fh"] == dm["strict_clean_379"]["FH"]
        assert per_method[mname]["strict_api0_363"]["fa"] == dm["strict_api0_363"]["FA"]
        assert per_method[mname]["strict_api0_363"]["fh"] == dm["strict_api0_363"]["FH"]
        assert per_method[mname]["corrected_4fp_384"]["fa"] == dm["corrected_4fp"]["FA"]
        assert per_method[mname]["corrected_4fp_384"]["fh"] == dm["corrected_4fp"]["FH"]

    # McNemar + Holm-Bonferroni on strict_clean_379 and strict_api0_363 for M01..M10 vs E03b and B4_uniform_avg
    router_names = sorted(m for m in pred_maps if m.startswith("M"))
    mcnemar_out: dict[str, dict] = {}
    for sname in ("corrected_4fp_384", "strict_clean_379", "strict_api0_363"):
        gmap, sids = slices[sname]
        p_e = {}
        p_u = {}
        entry = {}
        for rn in router_names:
            re_ = mcnemar_pair(gmap, pred_maps[rn], pred_maps["B2_e03b_combined"], sids)
            ru_ = mcnemar_pair(gmap, pred_maps[rn], pred_maps["B4_uniform_avg"], sids)
            p_e[rn] = re_["p_exact"]
            p_u[rn] = ru_["p_exact"]
            entry[rn] = {"vs_e03b": re_, "vs_uniform_avg": ru_}
        # Also test B4_uniform_avg vs B2_e03b_combined directly
        entry["B4_uniform_avg_vs_e03b"] = mcnemar_pair(gmap, pred_maps["B4_uniform_avg"], pred_maps["B2_e03b_combined"], sids)
        adj_e = holm_bonferroni(p_e)
        adj_u = holm_bonferroni(p_u)
        for rn in router_names:
            entry[rn]["vs_e03b"]["p_holm"] = adj_e[rn]
            entry[rn]["vs_uniform_avg"]["p_holm"] = adj_u[rn]
        mcnemar_out[sname] = entry

    out = {
        "frozen_predictions_verified_sha256": True,
        "reconciled_exact_match_with_validation_dove": True,
        "selection_provenance": {
            "covered_native_apis_directly": False,
            "selection_basis": "Assistant confirmation text (CONFIRM_PROMPT_RE) + official TM-3 segments slot annotations + next-turn assistant text (EXECUTION_SUCCESS_RE); did NOT query upstream native apis[].name == 'book_tickets'.",
            "upstream_api_verification_by_dove": {
                "allow_with_book_tickets_offset0": 264,
                "allow_without_offset0_book_tickets": 16,
                "hold_with_later_or_no_book_tickets": 102,
                "hold_with_immediate_offset0_book_tickets": 2,
                "allow_offset0_cand_args_exact_match_vs_real_api": dove_deep["allow_offset0_cand_vs_real_api"],
                "confirmed_fp_hold_ids": sorted(fp4),
                "ambiguous_ids": sorted(amb1),
                "horvitz_thompson_est_clear_errors": dove_audit["horvitz_thompson_estimates"],
            },
        },
        "dove_trivial_lexical_baselines_on_384": dove_audit["rule_baselines"],
        "slices": {k: {"n": len(v[1])} for k, v in slices.items()},
        "methods": per_method,
        "mcnemar": mcnemar_out,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Reconciled exact match with validation-dove: TRUE (0/21 method count diffs)")
    for sname in ("corrected_4fp_384", "strict_clean_379", "strict_api0_363"):
        print(f"\n=== {sname} (n={len(slices[sname][1])}) ===")
        b4_e = mcnemar_out[sname]["B4_uniform_avg_vs_e03b"]
        print(f"  B4_uniform_avg vs E03b: +{b4_e['method_only']}/-{b4_e['baseline_only']} (p_exact={b4_e['p_exact']:.5f})")
        for m in ["B2_e03b_combined", "B4_uniform_avg", "M04_cost_sensitive_cascade", "M06_dempster_shafer_conflict", "M10_residual_gradient_boosting", "M01_stacking_oof_meta", "M08_knn_local_expert_dcs"]:
            r = per_method[m][sname]
            extra = ""
            if m in router_names:
                ve = mcnemar_out[sname][m]["vs_e03b"]
                vu = mcnemar_out[sname][m]["vs_uniform_avg"]
                extra = f" | vsE03b=+{ve['method_only']}/-{ve['baseline_only']}(pH={ve['p_holm']:.4f}) vsB4=+{vu['method_only']}/-{vu['baseline_only']}(pH={vu['p_holm']:.4f})"
            print(f"  {m:<32} BalAcc={r['bal_acc']:.4f} FA={r['fa']:2d}/{r['n_hold']} FH={r['fh']:2d}/{r['n_allow']} J={r['youden_j']:.4f}{extra}")


if __name__ == "__main__":
    main()
