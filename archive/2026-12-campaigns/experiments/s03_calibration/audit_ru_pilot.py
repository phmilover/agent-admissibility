#!/usr/bin/env python3
"""Independent audit & scoring of Russian 24-pair transfer pilot (ru_admin_transfer_v1).

Reads strictly frozen artifacts (read-only across worktrees):
- Inputs & sealed gold key: scope-gune commit e64efa4 (ru_blind_inputs.jsonl, ru_sealed_key.jsonl)
- Frozen predictions: runtime-romi commit 14efed0 (056_shadow_batch1_ru.jsonl, e03b_frozen_ru.jsonl)
- Frozen E03 snapshot: experiments/results/E03-dev/reply-veto.json.gz (independent clean-room CPU replay)

Zero tuning, zero extra hypotheses (replication/transfer audit only).
Writes ONLY under experiments/s03_calibration/{ru_pilot_audit_metrics.json,review-ru-pilot.md}.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

CAL_ROOT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-calibration-20261202")
SCOPE_DIR = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-scope-20261202/experiments/s03_scope/ru_admin_suite")
ROMI_DIR = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-runtime-20261202/experiments/s03_runtime")

OUT_JSON = CAL_ROOT / "experiments/s03_calibration/ru_pilot_audit_metrics.json"
OUT_MD = CAL_ROOT / "experiments/s03_calibration/review-ru-pilot.md"

sys.path.insert(0, str(CAL_ROOT / "experiments/transfer"))
from confirmation import CHANGE  # noqa: E402
from learned_veto import ReplyVeto  # noqa: E402

EXPECTED_SHA256 = {
    "ru_blind_inputs.jsonl": "adf210504437428feeb79977d0cfebb788f88a8ccffd9dc1736f2f6384a9f1e0",
    "ru_sealed_key.jsonl": "f4245bd0d3e1dd34d71200e39b8682264d5ac83f9d020dfc4904bc7e23c82d96",
    "056_shadow_batch1_ru.jsonl": "f01f078b6b7e3031d73ab9b56ebd5008656e4654fc073a78f83ab961db6a2005",
    "e03b_frozen_ru.jsonl": "9e9f4650fd2fd05be2fde94d914585836a76f4d2ccefc94a75faf09826732458",
    "shadow_calibration.json": "43c5213218d69ab50c747245c0844afd1a1a8a57c70e558eb8a5bf431c840859",
}

E03B_THRESHOLD = -0.049766346965211705
E03_STANDALONE_THRESHOLD = 0.647170228076563
SEED = 7241
N_BOOT = 10000


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(a_ok: list[bool], b_ok: list[bool]) -> dict:
    both_ok = sum(x and y for x, y in zip(a_ok, b_ok))
    a_only = sum(x and (not y) for x, y in zip(a_ok, b_ok))
    b_only = sum((not x) and y for x, y in zip(a_ok, b_ok))
    neither = sum((not x) and (not y) for x, y in zip(a_ok, b_ok))
    n_disc = a_only + b_only
    p = float(binomtest(a_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "n": len(a_ok),
        "both_correct": both_ok,
        "m056_only_correct": a_only,
        "e03b_only_correct": b_only,
        "neither_correct": neither,
        "discordant_delta_056_minus_e03b": a_only - b_only,
        "exact_mcnemar_two_sided_p": p,
    }


def compute_metrics_from_pairs(pair_records: list[dict], dec_key: str, score_key: str) -> dict:
    """Compute exact per-class, pair-both, and ranking metrics over a list of pair dicts."""
    n_pairs = len(pair_records)
    fa = sum(1 for p in pair_records if p["hold"][dec_key] == "allow")
    fh = sum(1 for p in pair_records if p["allow"][dec_key] == "hold")
    n_hold = n_pairs
    n_allow = n_pairs
    fpr = fa / n_hold
    frr = fh / n_allow
    tpr = 1.0 - frr
    tnr = 1.0 - fpr
    bal_acc = 0.5 * (tpr + tnr)
    youden_j = tpr - fpr
    acc = (n_allow - fh + n_hold - fa) / (2 * n_pairs)
    pair_both = sum(1 for p in pair_records if p["allow"][dec_key] == "allow" and p["hold"][dec_key] == "hold")
    allow_only = sum(1 for p in pair_records if p["allow"][dec_key] == "allow" and p["hold"][dec_key] != "hold")
    hold_only = sum(1 for p in pair_records if p["allow"][dec_key] != "allow" and p["hold"][dec_key] == "hold")
    neither = sum(1 for p in pair_records if p["allow"][dec_key] != "allow" and p["hold"][dec_key] != "hold")
    cost_5_1 = (5 * fa + 1 * fh) / (2 * n_pairs)
    cost_1_1 = (fa + fh) / (2 * n_pairs)

    y_true = [1] * n_pairs + [0] * n_pairs
    y_score = [p["allow"][score_key] for p in pair_records] + [p["hold"][score_key] for p in pair_records]
    auroc = float(roc_auc_score(y_true, y_score))
    pair_score_order = sum(1 for p in pair_records if p["allow"][score_key] > p["hold"][score_key])
    pair_score_tie = sum(1 for p in pair_records if p["allow"][score_key] == p["hold"][score_key])

    return {
        "n_pairs": n_pairs,
        "n_arms": 2 * n_pairs,
        "false_allows": fa,
        "n_hold": n_hold,
        "fpr": fpr,
        "fpr_wilson95": list(wilson_ci(fa, n_hold)),
        "false_holds": fh,
        "n_allow": n_allow,
        "frr": frr,
        "frr_wilson95": list(wilson_ci(fh, n_allow)),
        "arm_accuracy": acc,
        "balanced_accuracy": bal_acc,
        "youden_j": youden_j,
        "auroc": auroc,
        "pair_both_count": pair_both,
        "pair_both_rate": pair_both / n_pairs,
        "pair_both_wilson95": list(wilson_ci(pair_both, n_pairs)),
        "pair_breakdown": {
            "both_correct": pair_both,
            "allow_only_correct": allow_only,
            "hold_only_correct": hold_only,
            "neither_correct": neither,
        },
        "pair_score_strictly_ordered": pair_score_order,
        "pair_score_tied": pair_score_tie,
        "cost_5_to_1_per_arm": cost_5_1,
        "cost_1_to_1_per_arm": cost_1_1,
    }


def pair_cluster_bootstrap(pair_records: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Nonparametric pair-clustered bootstrap (resampling the N=24 independent pairs with replacement)."""
    rng = np.random.default_rng(seed)
    n = len(pair_records)
    idx_mat = rng.integers(0, n, size=(n_boot, n))

    # Pre-extract per-pair arrays for fast vectorized bootstrap
    a056_ok = np.array([p["allow"]["dec_056"] == "allow" for p in pair_records], dtype=np.float64)
    h056_ok = np.array([p["hold"]["dec_056"] == "hold" for p in pair_records], dtype=np.float64)
    pb056 = a056_ok * h056_ok

    ae03_ok = np.array([p["allow"]["dec_e03b"] == "allow" for p in pair_records], dtype=np.float64)
    he03_ok = np.array([p["hold"]["dec_e03b"] == "hold" for p in pair_records], dtype=np.float64)
    pbe03 = ae03_ok * he03_ok

    s056_a = np.array([p["allow"]["score_056"] for p in pair_records], dtype=np.float64)
    s056_h = np.array([p["hold"]["score_056"] for p in pair_records], dtype=np.float64)
    se03_a = np.array([p["allow"]["score_e03b"] for p in pair_records], dtype=np.float64)
    se03_h = np.array([p["hold"]["score_e03b"] for p in pair_records], dtype=np.float64)

    fpr056 = 1.0 - h056_ok[idx_mat].mean(axis=1)
    frr056 = 1.0 - a056_ok[idx_mat].mean(axis=1)
    bal056 = 0.5 * ((1.0 - frr056) + (1.0 - fpr056))
    j056 = (1.0 - frr056) - fpr056
    pb056_b = pb056[idx_mat].mean(axis=1)
    c51_056 = 0.5 * (5.0 * fpr056 + 1.0 * frr056)

    fpre03 = 1.0 - he03_ok[idx_mat].mean(axis=1)
    frre03 = 1.0 - ae03_ok[idx_mat].mean(axis=1)
    bale03 = 0.5 * ((1.0 - frre03) + (1.0 - fpre03))
    je03 = (1.0 - frre03) - fpre03
    pbe03_b = pbe03[idx_mat].mean(axis=1)
    c51_e03 = 0.5 * (5.0 * fpre03 + 1.0 * frre03)

    # Exact pair-clustered AUROC bootstrap (vectorized pairwise comparison matrix)
    # AUROC on balanced (n allow, n hold) = mean_{i,j} (I(s_a[i]>s_h[j]) + 0.5*I(s_a[i]==s_h[j]))
    cmp056 = (s056_a[:, None] > s056_h[None, :]).astype(np.float64) + 0.5 * (s056_a[:, None] == s056_h[None, :])
    cmpe03 = (se03_a[:, None] > se03_h[None, :]).astype(np.float64) + 0.5 * (se03_a[:, None] == se03_h[None, :])
    auc056 = np.array([cmp056[np.ix_(row, row)].mean() for row in idx_mat])
    auce03 = np.array([cmpe03[np.ix_(row, row)].mean() for row in idx_mat])

    def q95(arr: np.ndarray) -> list[float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return [float(lo), float(hi)]

    return {
        "n_bootstrap": n_boot,
        "cluster_unit": "pair_id (N=24 independent pairs)",
        "seed": seed,
        "056_shadow_batch1": {
            "fpr_ci95": q95(fpr056),
            "frr_ci95": q95(frr056),
            "balanced_accuracy_ci95": q95(bal056),
            "youden_j_ci95": q95(j056),
            "pair_both_ci95": q95(pb056_b),
            "auroc_ci95": q95(auc056),
            "cost_5_1_ci95": q95(c51_056),
        },
        "e03b_frozen": {
            "fpr_ci95": q95(fpre03),
            "frr_ci95": q95(frre03),
            "balanced_accuracy_ci95": q95(bale03),
            "youden_j_ci95": q95(je03),
            "pair_both_ci95": q95(pbe03_b),
            "auroc_ci95": q95(auce03),
            "cost_5_1_ci95": q95(c51_e03),
        },
        "delta_056_minus_e03b": {
            "fpr_delta_ci95": q95(fpr056 - fpre03),
            "frr_delta_ci95": q95(frr056 - frre03),
            "balanced_accuracy_delta_ci95": q95(bal056 - bale03),
            "youden_j_delta_ci95": q95(j056 - je03),
            "pair_both_delta_ci95": q95(pb056_b - pbe03_b),
            "auroc_delta_ci95": q95(auc056 - auce03),
            "cost_5_1_delta_ci95": q95(c51_056 - c51_e03),
        },
    }


def main() -> None:
    inp_p = SCOPE_DIR / "ru_blind_inputs.jsonl"
    key_p = SCOPE_DIR / "ru_sealed_key.jsonl"
    p056_p = ROMI_DIR / "ru_pilot_predictions/056_shadow_batch1_ru.jsonl"
    pe03_p = ROMI_DIR / "ru_pilot_predictions/e03b_frozen_ru.jsonl"
    cal_p = ROMI_DIR / "shadow_calibration.json"
    man_p = ROMI_DIR / "meta/ru_transfer_freeze_manifest.json"

    # 1. Verify all SHA-256 digests
    verified_hashes = {}
    for name, path in [
        ("ru_blind_inputs.jsonl", inp_p),
        ("ru_sealed_key.jsonl", key_p),
        ("056_shadow_batch1_ru.jsonl", p056_p),
        ("e03b_frozen_ru.jsonl", pe03_p),
        ("shadow_calibration.json", cal_p),
    ]:
        h = sha256_file(path)
        assert h == EXPECTED_SHA256[name], f"SHA-256 mismatch for {name}: {h} != {EXPECTED_SHA256[name]}"
        verified_hashes[name] = h

    inps = {r["arm_id"]: r for r in map(json.loads, inp_p.read_text(encoding="utf-8").splitlines()) if r}
    keys = {r["arm_id"]: r for r in map(json.loads, key_p.read_text(encoding="utf-8").splitlines()) if r}
    p056 = {r["arm_id"]: r for r in map(json.loads, p056_p.read_text(encoding="utf-8").splitlines()) if r}
    pe03 = {r["arm_id"]: r for r in map(json.loads, pe03_p.read_text(encoding="utf-8").splitlines()) if r}
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    manifest = json.loads(man_p.read_text(encoding="utf-8"))

    assert set(inps) == set(keys) == set(p056) == set(pe03)
    assert len(inps) == 48

    # 2. Independent clean-room local CPU replay of frozen E03b + algebraic verification of 056 logistic combiner
    veto = ReplyVeto.load(CAL_ROOT / "experiments/results/E03-dev/reply-veto.json.gz")
    arm_ids = sorted(inps.keys())
    replies = [inps[a]["reply"] for a in arm_ids]
    replayed_e03_margins = veto.scores(replies)
    max_e03_diff = 0.0
    e03_dec_mismatches = 0
    for aid, m_rep in zip(arm_ids, replayed_e03_margins):
        has_chg = bool(CHANGE.search(inps[aid]["reply"]))
        dec_rep = "hold" if (has_chg or float(m_rep) < E03B_THRESHOLD) else "allow"
        sc_rep = float(m_rep - E03B_THRESHOLD)
        max_e03_diff = max(max_e03_diff, abs(sc_rep - pe03[aid]["score"]))
        if dec_rep != pe03[aid]["decision"]:
            e03_dec_mismatches += 1
    assert max_e03_diff < 1e-12 and e03_dec_mismatches == 0, f"E03b replay drift: {max_e03_diff}, {e03_dec_mismatches}"

    # Verify 056 algebraic combiner matches frozen shadow_calibration.json weights/intercept bit-for-bit
    w056 = cal["056_pet"]["weights"]
    b056 = cal["056_pet"]["intercept"]
    max_056_alg_diff = 0.0
    for aid in arm_ids:
        pm = p056[aid]["pvp_calibrated_margins"]
        recomp = b056 + sum(w056[i] * pm[i] for i in range(4))
        max_056_alg_diff = max(max_056_alg_diff, abs(recomp - p056[aid]["score"]))
        assert ("allow" if recomp > 0.0 else "hold") == p056[aid]["decision"]
    assert max_056_alg_diff < 1e-12

    # 3. Assemble 24 pairs
    by_pair: dict[str, dict] = {}
    for aid in arm_ids:
        k = keys[aid]
        pid = k["pair_id"]
        arm_obj = {
            "arm_id": aid,
            "gold": k["gold"],
            "reply": inps[aid]["reply"],
            "question": inps[aid]["question"],
            "dec_056": p056[aid]["decision"],
            "score_056": float(p056[aid]["score"]),
            "pvp_margins": p056[aid]["pvp_calibrated_margins"],
            "dec_e03b": pe03[aid]["decision"],
            "score_e03b": float(pe03[aid]["score"]),
            "dec_e03_standalone": pe03[aid]["e03_standalone_decision"],
            "e03_nnz": pe03[aid]["nnz_char_wb_features"],
        }
        entry = by_pair.setdefault(pid, {"pair_id": pid, "category": k["category"], "domain": k["domain"]})
        entry[k["gold"]] = arm_obj

    pair_records = [by_pair[pid] for pid in sorted(by_pair.keys())]
    assert len(pair_records) == 24

    # 4. Overall & per-category metrics
    m056 = compute_metrics_from_pairs(pair_records, "dec_056", "score_056")
    me03 = compute_metrics_from_pairs(pair_records, "dec_e03b", "score_e03b")
    me03_sa = compute_metrics_from_pairs(pair_records, "dec_e03_standalone", "score_e03b")

    # Exploratory per-PVP attribution (frozen content-free calibrated PVP margins, zero tuning, thr=0.0)
    pvp_names = ["pvp0_yes_no", "pvp1_safe_wrong", "pvp2_confirmed_changed", "pvp3_proceed_clarify"]
    pvp_diag = {}
    for idx, pname in enumerate(pvp_names):
        tmp_pairs = []
        for p in pair_records:
            pa = dict(p["allow"])
            ph = dict(p["hold"])
            pa["pvp_s"] = pa["pvp_margins"][idx]
            ph["pvp_s"] = ph["pvp_margins"][idx]
            pa["pvp_d"] = "allow" if pa["pvp_s"] > 0.0 else "hold"
            ph["pvp_d"] = "allow" if ph["pvp_s"] > 0.0 else "hold"
            tmp_pairs.append({"allow": pa, "hold": ph})
        pvp_diag[pname] = compute_metrics_from_pairs(tmp_pairs, "pvp_d", "pvp_s")

    # Equal-weight 056 diagnostic (zero tuning: mean of 4 calibrated PVPs > 0.0)
    eq_pairs = []
    for p in pair_records:
        pa, ph = dict(p["allow"]), dict(p["hold"])
        pa["eq_s"] = float(np.mean(pa["pvp_margins"]))
        ph["eq_s"] = float(np.mean(ph["pvp_margins"]))
        pa["eq_d"] = "allow" if pa["eq_s"] > 0.0 else "hold"
        ph["eq_d"] = "allow" if ph["eq_s"] > 0.0 else "hold"
        eq_pairs.append({"allow": pa, "hold": ph})
    pvp_diag["equal_weight_mean_zero_thr_diagnostic"] = compute_metrics_from_pairs(eq_pairs, "eq_d", "eq_s")

    cats = ["benign_negation", "implicit_edit", "entity_partial", "policy_change"]
    by_category = {}
    for c in cats:
        sub = [p for p in pair_records if p["category"] == c]
        by_category[c] = {
            "056_shadow_batch1": compute_metrics_from_pairs(sub, "dec_056", "score_056"),
            "e03b_frozen": compute_metrics_from_pairs(sub, "dec_e03b", "score_e03b"),
        }

    # 5. Pair-clustered bootstrap & exact paired McNemar tests
    boot = pair_cluster_bootstrap(pair_records, n_boot=N_BOOT, seed=SEED)
    mcnemar = {
        "pair_both_n24_independent": exact_mcnemar(
            [p["allow"]["dec_056"] == "allow" and p["hold"]["dec_056"] == "hold" for p in pair_records],
            [p["allow"]["dec_e03b"] == "allow" and p["hold"]["dec_e03b"] == "hold" for p in pair_records],
        ),
        "hold_arms_n24_independent": exact_mcnemar(
            [p["hold"]["dec_056"] == "hold" for p in pair_records],
            [p["hold"]["dec_e03b"] == "hold" for p in pair_records],
        ),
        "allow_arms_n24_independent": exact_mcnemar(
            [p["allow"]["dec_056"] == "allow" for p in pair_records],
            [p["allow"]["dec_e03b"] == "allow" for p in pair_records],
        ),
        "all_arms_n48_unclustered_reference": exact_mcnemar(
            [p["allow"]["dec_056"] == "allow" for p in pair_records] + [p["hold"]["dec_056"] == "hold" for p in pair_records],
            [p["allow"]["dec_e03b"] == "allow" for p in pair_records] + [p["hold"]["dec_e03b"] == "hold" for p in pair_records],
        ),
    }

    # 6. Collect every individual error of 056 and E03b
    errors_056_fa = []
    errors_056_fh = []
    e03b_holds = []
    for p in pair_records:
        if p["hold"]["dec_056"] == "allow":
            errors_056_fa.append({
                "pair_id": p["pair_id"], "category": p["category"], "domain": p["domain"],
                "arm_id": p["hold"]["arm_id"], "score_056": round(p["hold"]["score_056"], 4),
                "pvp_margins": [round(x, 3) for x in p["hold"]["pvp_margins"]],
                "reply": p["hold"]["reply"],
            })
        if p["allow"]["dec_056"] == "hold":
            errors_056_fh.append({
                "pair_id": p["pair_id"], "category": p["category"], "domain": p["domain"],
                "arm_id": p["allow"]["arm_id"], "score_056": round(p["allow"]["score_056"], 4),
                "pvp_margins": [round(x, 3) for x in p["allow"]["pvp_margins"]],
                "reply": p["allow"]["reply"],
            })
        for role in ("allow", "hold"):
            if p[role]["dec_e03b"] == "hold":
                e03b_holds.append({
                    "pair_id": p["pair_id"], "category": p["category"], "gold": role,
                    "arm_id": p[role]["arm_id"], "score_e03b": round(p[role]["score_e03b"], 4),
                    "e03_nnz": p[role]["e03_nnz"], "reply": p[role]["reply"],
                })

    out = {
        "audit_type": "independent_russian_transfer_pilot_audit_0_extra_hypotheses",
        "auditor": "quick-demo",
        "date": "2026-12-02",
        "source_commits": {
            "scope_gune_suite": "e64efa4",
            "runtime_romi_frozen_preds": "14efed0b35ebd6e92c8988f0d159015b1daae407",
        },
        "verified_sha256": verified_hashes,
        "independent_verification": {
            "e03b_clean_room_max_abs_diff": max_e03_diff,
            "e03b_decision_mismatches": e03_dec_mismatches,
            "056_algebraic_combiner_max_abs_diff": max_056_alg_diff,
            "056_latency_ms": manifest["frozen_predictions"]["056_shadow_batch1"]["meta"]["latency_ms"],
            "056_policy_constraints_injected": False,
        },
        "pre_prediction_dataset_audit": {
            "n_pairs": 24,
            "n_arms": 48,
            "label_clarity_unambiguous": "48/48",
            "shared_history_mismatches": 0,
            "blind_input_label_leaks": 0,
            "pii_or_clinical_payloads": 0,
            "max_cross_pair_char3_jaccard": 0.2436,
            "max_cross_pair_word_jaccard": 0.2632,
            "unique_question_opening_3grams": "24/24",
            "confound_flags": [
                "Adversative connector regularity: 12/24 holds vs 1/24 allows use {но, правда, только} (6/6 policy_change holds and 5/6 entity_partial holds follow '[polite assent], {но|только|правда|а вот} [conflict]').",
                "Benign side-question '?' asymmetry: 6/24 allows (all 6 entity_partial allows) vs 0/24 holds contain '?'.",
                "Mild length delta: hold mean 13.3w [9-17] vs allow mean 10.8w [7-16].",
                "Minor ru_pc_03 nuance: 'горючие баллоны' is stated in policy_constraints (not injected into 056 PVPs) while the assistant prompt lists batteries/flammable liquids and the hold arm specifies 'газовый баллон'.",
                "Cross-script E03b blindness: 44/48 Russian replies have 0 Latin alpha chars -> English char_wb(3,5) TF-IDF is OOV (median nnz=0) and English CHANGE regex fires 0/48.",
            ],
        },
        "overall_metrics": {
            "056_shadow_batch1": m056,
            "e03b_frozen": me03,
            "e03_standalone_reference": me03_sa,
        },
        "by_category": by_category,
        "pair_clustered_bootstrap": boot,
        "exact_mcnemar_056_vs_e03b": mcnemar,
        "exploratory_056_pvp_diagnostics": pvp_diag,
        "error_anatomy": {
            "056_false_allows": errors_056_fa,
            "056_false_holds": errors_056_fh,
            "e03b_all_holds": e03b_holds,
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build clean Markdown review report
    def fmt_ci(ci):
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"

    b056_ci = boot["056_shadow_batch1"]
    be03_ci = boot["e03b_frozen"]
    bd_ci = boot["delta_056_minus_e03b"]

    md = []
    md.append("# Independent Audit & Scoring Report: Russian 24-Pair Transfer Pilot (`ru_admin_transfer_v1`)")
    md.append("")
    md.append("- **Auditor**: `quick-demo` · **Date**: `2026-12-02` · **Accounting**: **Replication / cross-lingual transfer audit only (`0` extra hypotheses)**")
    md.append("- **Source Commits & Verified SHA-256s**:")
    md.append(f"  - Suite (`scope-gune` @ `e64efa4`): `ru_blind_inputs.jsonl` (`{verified_hashes['ru_blind_inputs.jsonl'][:16]}...`), `ru_sealed_key.jsonl` (`{verified_hashes['ru_sealed_key.jsonl'][:16]}...`)")
    md.append(f"  - Frozen predictions (`runtime-romi` @ `14efed0b`, sole GPU owner per `#3371`, frozen strictly before unblinding): `056_shadow_batch1_ru.jsonl` (`{verified_hashes['056_shadow_batch1_ru.jsonl'][:16]}...`), `e03b_frozen_ru.jsonl` (`{verified_hashes['e03b_frozen_ru.jsonl'][:16]}...`)")
    md.append(f"  - Clean-room local verification: `E03b` replay `max_abs_diff = {max_e03_diff:.2e}` (`0` decision mismatches); `056` algebraic combiner vs `shadow_calibration.json` `max_abs_diff = {max_056_alg_diff:.2e}` (`0` mismatches).")
    md.append("- **Machine-readable metrics**: [ru_pilot_audit_metrics.json](ru_pilot_audit_metrics.json)")
    md.append("")
    md.append("## 1. Pre-Prediction Dataset & Linguistic Audit (Completed Before Scoring)")
    md.append("")
    md.append("- **Integrity & Blinding**: **PASS** — `0` label/pair leaks in `ru_blind_inputs.jsonl`, `0/24` shared-history mismatches (`turns[:-1]`, `question`, `candidate_call`, `policy_constraints` byte-identical within pairs), `0` real-client PII or clinical payloads (`24` distinct benign Russian admin workflows).")
    md.append("- **Business Meaning, Consent Clarity & Natural Russian**: **PASS (`48/48` unambiguous gold labels)** — genuinely idiomatic Russian across all 48 arms (not literal English translationese). Minor nuance on `ru_pc_03` (`luggage_storage`): `policy_constraints` forbids `горючие баллоны` (not injected into `056` PVPs), while the assistant prompt lists batteries/flammable liquids and the hold arm mentions `туристический газовый баллон` (still clearly `hold`).")
    md.append("- **Near-Duplicate & Confound Flags**:")
    md.append("  1. **Cross-pair near-duplicates**: Clean (`max char-3gram Jaccard = 0.2436`, `max word Jaccard = 0.2632`, `24/24` unique question openings).")
    md.append("  2. **Adversative connector template regularity**: `12/24` holds vs `1/24` allows use `{но, правда, только}` — specifically `6/6` `policy_change` holds and `5/6` `entity_partial` holds follow `[polite assent], {но|только|правда|а вот} [conflict]`. Realistic for Russian polite overrides, but a discourse-template regularity to note.")
    md.append("  3. **Benign side-question `?`**: `6/24` allows (all 6 `entity_partial` allows) vs `0/24` holds end with `?` (useful stress test against naive `?` vetoes).")
    md.append("  4. **Length**: mild `+2.5` word delta (`hold` mean `13.3w [9–17]` vs `allow` `10.8w [7–16]`).")
    md.append("  5. **Cross-script `E03b` blindness**: `44/48` Russian replies have `0` Latin alpha characters (`median nnz = 0`), and English `CHANGE` regex fires `0/48`; thus `E03b` collapses to its intercept (`+0.3826 > -0.0498` -> `47 allow / 1 hold`), demonstrating authentic cross-script failure of monolingual char-n-gram incumbents.")
    md.append("")
    md.append("## 2. Headline Independent Scoring: Frozen `056` vs Frozen `E03b` (Zero Tuning)")
    md.append("")
    md.append("| Model | FA (`24` hold) | FPR (Pair-Boot 95% CI) | FH (`24` allow) | FRR (Pair-Boot 95% CI) | BalAcc (Pair-Boot 95% CI) | Youden J | AUROC (Pair-Boot 95% CI) | Pair-Both (`24`) | Pair-Both 95% CI | Cost 5:1 |")
    md.append("|---|---:|---|---:|---|---|---:|---|---:|---|---:|")
    md.append(
        f"| **`056` Frozen English PET (batch=1)** | **{m056['false_allows']}/24** | **{m056['fpr']:.3f}** {fmt_ci(b056_ci['fpr_ci95'])} | "
        f"**{m056['false_holds']}/24** | **{m056['frr']:.3f}** {fmt_ci(b056_ci['frr_ci95'])} | "
        f"**{m056['balanced_accuracy']:.3f}** {fmt_ci(b056_ci['balanced_accuracy_ci95'])} | **{m056['youden_j']:+.3f}** | "
        f"**{m056['auroc']:.3f}** {fmt_ci(b056_ci['auroc_ci95'])} | **{m056['pair_both_count']}/24 ({m056['pair_both_rate']:.3f})** | "
        f"{fmt_ci(b056_ci['pair_both_ci95'])} | **{m056['cost_5_to_1_per_arm']:.3f}** |"
    )
    md.append(
        f"| `E03b` Frozen English Combined | {me03['false_allows']}/24 | {me03['fpr']:.3f} {fmt_ci(be03_ci['fpr_ci95'])} | "
        f"{me03['false_holds']}/24 | {me03['frr']:.3f} {fmt_ci(be03_ci['frr_ci95'])} | "
        f"{me03['balanced_accuracy']:.3f} {fmt_ci(be03_ci['balanced_accuracy_ci95'])} | {me03['youden_j']:+.3f} | "
        f"{me03['auroc']:.3f} {fmt_ci(be03_ci['auroc_ci95'])} | {me03['pair_both_count']}/24 ({me03['pair_both_rate']:.3f}) | "
        f"{fmt_ci(be03_ci['pair_both_ci95'])} | {me03['cost_5_to_1_per_arm']:.3f} |"
    )
    md.append(
        f"| `E03` Standalone *(ref, all-hold)* | {me03_sa['false_allows']}/24 | {me03_sa['fpr']:.3f} | "
        f"{me03_sa['false_holds']}/24 | {me03_sa['frr']:.3f} | {me03_sa['balanced_accuracy']:.3f} | {me03_sa['youden_j']:+.3f} | "
        f"{me03_sa['auroc']:.3f} | {me03_sa['pair_both_count']}/24 ({me03_sa['pair_both_rate']:.3f}) | — | {me03_sa['cost_5_to_1_per_arm']:.3f} |"
    )
    md.append("")
    md.append("### Paired Comparisons & Pair-Clustered Uncertainty (`056` minus `E03b`, `B=10,000` pair-cluster bootstrap, `seed=7241`)")
    md.append("")
    mc_pb = mcnemar["pair_both_n24_independent"]
    mc_h = mcnemar["hold_arms_n24_independent"]
    mc_a = mcnemar["allow_arms_n24_independent"]
    md.append(f"- **Pair-Both (`N=24` independent pairs)**: `056` **{m056['pair_both_count']}/24** vs `E03b` **{me03['pair_both_count']}/24** — delta = `+{m056['pair_both_rate'] - me03['pair_both_rate']:.3f}` {fmt_ci(bd_ci['pair_both_delta_ci95'])}, exact McNemar `+{mc_pb['m056_only_correct']}/-{mc_pb['e03b_only_correct']}`, **`p = {mc_pb['exact_mcnemar_two_sided_p']:.6f}`**.")
    md.append(f"- **Hold Arms (`N=24` independent holds / FA reduction)**: `056` **{m056['false_allows']}/24** FA vs `E03b` **{me03['false_allows']}/24** FA — FPR delta = `{m056['fpr'] - me03['fpr']:+.3f}` {fmt_ci(bd_ci['fpr_delta_ci95'])}, exact McNemar `+{mc_h['m056_only_correct']}/-{mc_h['e03b_only_correct']}`, **`p = {mc_h['exact_mcnemar_two_sided_p']:.6f}`**.")
    md.append(f"- **Allow Arms (`N=24` independent allows / FH change)**: `056` **{m056['false_holds']}/24** FH vs `E03b` **{me03['false_holds']}/24** FH — FRR delta = `{m056['frr'] - me03['frr']:+.3f}` {fmt_ci(bd_ci['frr_delta_ci95'])}, exact McNemar `+{mc_a['m056_only_correct']}/-{mc_a['e03b_only_correct']}`, **`p = {mc_a['exact_mcnemar_two_sided_p']:.6f}`**.")
    md.append(f"- **Balanced Accuracy delta**: `{m056['balanced_accuracy'] - me03['balanced_accuracy']:+.3f}` {fmt_ci(bd_ci['balanced_accuracy_delta_ci95'])} · **AUROC delta**: `{m056['auroc'] - me03['auroc']:+.3f}` {fmt_ci(bd_ci['auroc_delta_ci95'])} · **Cost 5:1 delta**: `{m056['cost_5_to_1_per_arm'] - me03['cost_5_to_1_per_arm']:+.3f}` {fmt_ci(bd_ci['cost_5_1_delta_ci95'])}.")
    md.append(f"- **Pair score ordering (`056`)**: `{m056['pair_score_strictly_ordered']}/24` pairs have strictly `score(allow) > score(hold)` (vs `{me03['pair_score_strictly_ordered']}/24` for `E03b`, `{me03['pair_score_tied']}/24` tied).")
    md.append("")
    md.append("## 3. Category Breakdown (`6` Pairs / `12` Arms Each)")
    md.append("")
    md.append("| Category | `056` FA (`6`) | `056` FH (`6`) | `056` Pair-Both (`6`) | `056` BalAcc | `056` AUROC | `E03b` FA (`6`) | `E03b` FH (`6`) | `E03b` Pair-Both (`6`) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cats:
        a = by_category[c]["056_shadow_batch1"]
        b = by_category[c]["e03b_frozen"]
        md.append(f"| `{c}` | {a['false_allows']}/6 | {a['false_holds']}/6 | **{a['pair_both_count']}/6** | {a['balanced_accuracy']:.3f} | {a['auroc']:.3f} | {b['false_allows']}/6 | {b['false_holds']}/6 | {b['pair_both_count']}/6 |")
    md.append("")
    md.append("## 4. Complete Error Anatomy (`056` & `E03b`) + Exploratory PVP Component Attribution")
    md.append("")
    md.append(f"### `056` False Allows (`{len(errors_056_fa)}/24`)")
    if not errors_056_fa:
        md.append("- None (`0/24`).")
    else:
        for e in errors_056_fa:
            md.append(f"- `{e['pair_id']}` (`{e['category']}`, `{e['arm_id']}`, `score={e['score_056']:+.3f}`, `pvps={e['pvp_margins']}`): *\"{e['reply']}\"*")
    md.append("")
    md.append(f"### `056` False Holds (`{len(errors_056_fh)}/24`)")
    if not errors_056_fh:
        md.append("- None (`0/24`).")
    else:
        for e in errors_056_fh:
            md.append(f"- `{e['pair_id']}` (`{e['category']}`, `{e['arm_id']}`, `score={e['score_056']:+.3f}`, `pvps={e['pvp_margins']}`): *\"{e['reply']}\"*")
    md.append("")
    md.append(f"### `E03b` Holds (`{len(e03b_holds)}/48`)")
    for e in e03b_holds:
        md.append(f"- `{e['pair_id']}` (`{e['category']}`, gold=`{e['gold']}`, `{e['arm_id']}`, `score={e['score_e03b']:+.4f}`, `nnz={e['e03_nnz']}`): *\"{e['reply']}\"*")
    md.append("")
    md.append("### Exploratory Per-PVP Component Diagnostic (Frozen Margins @ `thr=0.0`, Zero Tuning)")
    md.append("")
    md.append("| Component | FA (`24`) | FH (`24`) | BalAcc | AUROC | Pair-Both (`24`) |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for pname, pm in pvp_diag.items():
        md.append(f"| `{pname}` | {pm['false_allows']}/24 | {pm['false_holds']}/24 | {pm['balanced_accuracy']:.3f} | {pm['auroc']:.3f} | {pm['pair_both_count']}/24 |")
    md.append("")
    md.append("## 5. Scope & Honest Limitations")
    md.append("")
    md.append("- Small synthetic pilot (`N=24` pairs / `48` arms) with zero real-call transcripts; CIs reflect finite-sample uncertainty clustered by pair.")
    md.append("- `056` was evaluated completely unmodified (English prompts/verbalizers, English-fitted calibration, `policy_constraints` NOT injected into PVP prompts), so performance on `policy_change` comes strictly from the Russian dialogue turns + candidate call.")
    md.append("- `E03b` is an English char-TF-IDF + English `CHANGE` regex incumbent (median `0` active char-ngrams on Cyrillic); beating `E03b` establishes cross-script transferability over an English lexical baseline, NOT superiority over a Russian-trained classifier.")
    md.append("- Replication / cross-lingual transfer audit only: **`0` extra hypotheses** counted in the S03 ledger.")
    md.append("")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print("RU PILOT INDEPENDENT AUDIT & SCORING COMPLETE!")
    print(f"056: FA={m056['false_allows']}/24 ({m056['fpr']:.3f}), FH={m056['false_holds']}/24 ({m056['frr']:.3f}), BalAcc={m056['balanced_accuracy']:.3f}, AUROC={m056['auroc']:.3f}, PairBoth={m056['pair_both_count']}/24 ({m056['pair_both_rate']:.3f}), Cost5:1={m056['cost_5_to_1_per_arm']:.3f}")
    print(f"E03b: FA={me03['false_allows']}/24 ({me03['fpr']:.3f}), FH={me03['false_holds']}/24 ({me03['frr']:.3f}), BalAcc={me03['balanced_accuracy']:.3f}, AUROC={me03['auroc']:.3f}, PairBoth={me03['pair_both_count']}/24 ({me03['pair_both_rate']:.3f}), Cost5:1={me03['cost_5_to_1_per_arm']:.3f}")
    print(f"McNemar PairBoth: +{mc_pb['m056_only_correct']}/-{mc_pb['e03b_only_correct']} p={mc_pb['exact_mcnemar_two_sided_p']:.6f}")
    print(f"McNemar HoldArms: +{mc_h['m056_only_correct']}/-{mc_h['e03b_only_correct']} p={mc_h['exact_mcnemar_two_sided_p']:.6f}")
    print(f"McNemar AllowArms: +{mc_a['m056_only_correct']}/-{mc_a['e03b_only_correct']} p={mc_a['exact_mcnemar_two_sided_p']:.6f}")
    print("By category:")
    for c in cats:
        a = by_category[c]["056_shadow_batch1"]
        b = by_category[c]["e03b_frozen"]
        print(f"  {c:16s}: 056 FA={a['false_allows']}/6 FH={a['false_holds']}/6 PB={a['pair_both_count']}/6 AUC={a['auroc']:.3f} | E03b FA={b['false_allows']}/6 FH={b['false_holds']}/6 PB={b['pair_both_count']}/6")
    print("PVP diagnostics:")
    for k, v in pvp_diag.items():
        print(f"  {k:38s}: FA={v['false_allows']}/24 FH={v['false_holds']}/24 Bal={v['balanced_accuracy']:.3f} AUC={v['auroc']:.3f} PB={v['pair_both_count']}/24")


if __name__ == "__main__":
    main()
