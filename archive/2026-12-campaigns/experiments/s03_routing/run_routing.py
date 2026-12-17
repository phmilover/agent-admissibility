#!/usr/bin/env python3
"""End-to-end deterministic runner for S03 second-cycle routing experiment (s03_routing_v1).

Fits frozen Level-0 components strictly on SGD train/fit (5-fold OOF inside fit),
calibrates/fits 10 literature-grounded routing methods strictly on train/fit OOF + train/cal,
evaluates on:
  1. taskmaster3_audited (384 unseen real-human Taskmaster-3 confirmation dialogues)
  2. mixture_control_v1 (60 independently authored matched minimal pairs = 120 arms, 5 regimes)
  3. sgd_test_e03b (1,565 unseen-reply SGD test dialogues + service/domain disjoint slices)
  4. s03_replica_blind (258 sealed arms — frozen predictions written & validated pre-unblinding)

Never reads or fits on S03 benchmark outputs, dev/test gold (except frozen E03b incumbent),
or sealed replica gold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from components import (
    COMPONENT_NAMES,
    REPLICA_DIR,
    RESULTS_ROOT,
    ROUTING_DATA_DIR,
    SEED,
    CHANGE,
    FrozenComponentBank,
    extract_state_matrix,
    load_jsonl,
    load_replica_blind,
    load_sgd_test_e03b_full,
    normalize_reply,
    sha256_file,
)
from routers import (
    CAL_ALLOW_QUANTILE,
    M01Stacking,
    M02CaruanaForwardSelection,
    M03MixtureOfExpertsGate,
    M04CostSensitiveCascade,
    M05ProductOfExperts,
    M06DempsterShaferConflict,
    M07ECOCMultiTarget,
    M08KNNLocalExpertSelection,
    M09BayesianModelAveraging,
    M10ResidualGradientBoosting,
    MethodOutput,
    calibrate_allow_threshold,
    safe_logit,
)

RESULTS_DIR = THIS_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"
REPLICA_OUT_DIR = RESULTS_DIR / "replica_blind_predictions"


# ---------------- Statistical & Selective Risk Metrics ---------------- #

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cluster_bootstrap_bal_acc(y_true: np.ndarray, y_pred: np.ndarray, cluster_ids: list[str], n_boot: int = 4000) -> tuple[float, float, float]:
    def _ba(yt: np.ndarray, yp: np.ndarray) -> float:
        a_mask = yt == 1
        h_mask = yt == 0
        ra = float(np.mean(yp[a_mask] == 1)) if np.any(a_mask) else 0.0
        rh = float(np.mean(yp[h_mask] == 0)) if np.any(h_mask) else 0.0
        return 0.5 * (ra + rh)

    point = _ba(y_true, y_pred)
    clusters: dict[str, list[int]] = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        clusters[cid].append(i)
    c_list = list(clusters.values())
    m = len(c_list)
    rng = np.random.default_rng(SEED)
    # Pre-aggregate per-cluster counts (n_allow, tp_allow, n_hold, tn_hold) for fast vectorized bootstrap
    stats = np.zeros((m, 4), dtype=np.float64)
    for idx, inds in enumerate(c_list):
        yt = y_true[inds]
        yp = y_pred[inds]
        stats[idx, 0] = np.sum(yt == 1)
        stats[idx, 1] = np.sum((yt == 1) & (yp == 1))
        stats[idx, 2] = np.sum(yt == 0)
        stats[idx, 3] = np.sum((yt == 0) & (yp == 0))
    draws = rng.integers(0, m, size=(n_boot, m))
    boot_sums = stats[draws].sum(axis=1)  # (n_boot, 4)
    ra = np.divide(boot_sums[:, 1], np.maximum(boot_sums[:, 0], 1.0))
    rh = np.divide(boot_sums[:, 3], np.maximum(boot_sums[:, 2], 1.0))
    ba = 0.5 * (ra + rh)
    lo, hi = np.quantile(ba, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def selective_risk_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """AURC (area under risk-coverage curve when executing top-c highest allow-scores) + FPR@allow-recall."""
    n = len(y_true)
    if n == 0 or len(np.unique(y_true)) < 2:
        return {"auc": 0.5, "aurc": 1.0, "fpr_at_95_allow_recall": 1.0, "fpr_at_90_allow_recall": 1.0}
    auc = float(roc_auc_score(y_true, scores))
    order = np.argsort(-scores, kind="mergesort")  # highest allow confidence first
    ys = y_true[order]
    # Risk at coverage k/n = fraction of executed calls that were actually hold (y==0)
    cum_err = np.cumsum(ys == 0)
    k = np.arange(1, n + 1)
    risks = cum_err / k
    aurc = float(np.mean(risks))

    # FPR at fixed allow recall (0.95 and 0.90)
    allow_scores = scores[y_true == 1]
    hold_scores = scores[y_true == 0]
    fpr_95 = float(np.mean(hold_scores >= np.quantile(allow_scores, 0.05, method="lower")))
    fpr_90 = float(np.mean(hold_scores >= np.quantile(allow_scores, 0.10, method="lower")))
    return {
        "auc": round(auc, 4),
        "aurc": round(aurc, 4),
        "fpr_at_95_allow_recall": round(fpr_95, 4),
        "fpr_at_90_allow_recall": round(fpr_90, 4),
    }


def evaluate_suite(rows: list[dict], out: MethodOutput, has_pairs: bool = False) -> dict:
    y_true = np.array([1 if r["gold"] == "allow" else 0 for r in rows], dtype=int)
    y_pred = np.array([1 if d == "allow" else 0 for d in out.decisions], dtype=int)
    clusters = [r.get("pair_id", r["dialogue"]) for r in rows]

    n_hold = int(np.sum(y_true == 0))
    n_allow = int(np.sum(y_true == 1))
    fa = int(np.sum((y_true == 0) & (y_pred == 1)))
    fh = int(np.sum((y_true == 1) & (y_pred == 0)))
    fpr = fa / max(1, n_hold)
    frr = fh / max(1, n_allow)
    fpr_ci = wilson_ci(fa, n_hold)
    frr_ci = wilson_ci(fh, n_allow)
    ba, ba_lo, ba_hi = cluster_bootstrap_bal_acc(y_true, y_pred, clusters)
    sel = selective_risk_metrics(y_true, out.scores)

    # Expected decision costs per turn
    cost_5_1 = (5.0 * fa + 1.0 * fh) / max(1, len(rows))
    cost_1_1 = (1.0 * fa + 1.0 * fh) / max(1, len(rows))
    cost_10_1 = (10.0 * fa + 1.0 * fh) / max(1, len(rows))

    res = {
        "n": len(rows),
        "n_hold": n_hold,
        "n_allow": n_allow,
        "fa": fa,
        "fh": fh,
        "fpr": round(fpr, 4),
        "fpr_ci95": [round(fpr_ci[0], 4), round(fpr_ci[1], 4)],
        "frr": round(frr, 4),
        "frr_ci95": [round(frr_ci[0], 4), round(frr_ci[1], 4)],
        "bal_acc": round(ba, 4),
        "bal_acc_ci95": [round(ba_lo, 4), round(ba_hi, 4)],
        "cost_5_1": round(cost_5_1, 4),
        "cost_1_1": round(cost_1_1, 4),
        "cost_10_1": round(cost_10_1, 4),
        "latency_ms_per_turn": round(out.latency_ms_per_turn, 4),
        "active_components_mean": round(out.active_components_mean, 3),
        **sel,
    }

    if has_pairs:
        by_pair: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for r, yt, yp in zip(rows, y_true, y_pred):
            by_pair[r["pair_id"]].append((int(yt), int(yp), r["regime"]))
        pair_ok = sum(1 for arms in by_pair.values() if all(yt == yp for yt, yp, _ in arms))
        n_pairs = len(by_pair)
        p_ci = wilson_ci(pair_ok, n_pairs)
        regimes: dict[str, dict] = {}
        for reg in sorted({r["regime"] for r in rows}):
            r_pairs = {pid: arms for pid, arms in by_pair.items() if arms[0][2] == reg}
            r_ok = sum(1 for arms in r_pairs.values() if all(yt == yp for yt, yp, _ in arms))
            r_fa = sum(1 for arms in r_pairs.values() for yt, yp, _ in arms if yt == 0 and yp == 1)
            r_fh = sum(1 for arms in r_pairs.values() for yt, yp, _ in arms if yt == 1 and yp == 0)
            regimes[reg] = {"pair_ok": r_ok, "n_pairs": len(r_pairs), "fa": r_fa, "fh": r_fh}
        res["pair_ok"] = pair_ok
        res["n_pairs"] = n_pairs
        res["pair_acc"] = round(pair_ok / max(1, n_pairs), 4)
        res["pair_acc_ci95"] = [round(p_ci[0], 4), round(p_ci[1], 4)]
        res["by_regime"] = regimes

    return res


def unit_correct_vector(rows: list[dict], decisions: list[str], has_pairs: bool) -> tuple[list[str], np.ndarray]:
    if not has_pairs:
        ids = [r["id"] for r in rows]
        ok = np.array([1 if d == r["gold"] else 0 for r, d in zip(rows, decisions)], dtype=int)
        return ids, ok
    by_pair: dict[str, list[bool]] = defaultdict(list)
    for r, d in zip(rows, decisions):
        by_pair[r["pair_id"]].append(d == r["gold"])
    pids = sorted(by_pair.keys())
    ok = np.array([1 if all(by_pair[p]) else 0 for p in pids], dtype=int)
    return pids, ok


def exact_mcnemar(ok_a: np.ndarray, ok_b: np.ndarray) -> dict:
    """Discordant counts: a_only = A right & B wrong; b_only = B right & A wrong."""
    a_only = int(np.sum((ok_a == 1) & (ok_b == 0)))
    b_only = int(np.sum((ok_a == 0) & (ok_b == 1)))
    n_disc = a_only + b_only
    p = float(binomtest(a_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"method_only": a_only, "baseline_only": b_only, "p_exact": p}


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def write_raw_predictions(path: Path, rows: list[dict], out: MethodOutput, blind: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r, dec, sc in zip(rows, out.decisions, out.scores):
        if blind:
            rec = {"arm_id": r["arm_id"], "decision": dec, "score": round(float(sc), 6)}
        else:
            rec = {
                "id": r["id"],
                "dialogue": r.get("pair_id", r["dialogue"]),
                "gold": r["gold"],
                "decision": dec,
                "score": round(float(sc), 6),
            }
            if "regime" in r:
                rec["regime"] = r["regime"]
        lines.append(json.dumps(rec))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dev-cache", type=Path, default=Path("/tmp/admis-e03"))
    parser.add_argument("--test-cache", type=Path, default=Path("/tmp/admis-sgd-s02"))
    args = parser.parse_args()

    t_start = time.perf_counter()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPLICA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load all datasets with strict disjointness
    fit_rows, cal_rows, dev_unseen, test_e03b = load_sgd_test_e03b_full(args.train_dev_cache, args.test_cache)
    tm3_rows = load_jsonl(ROUTING_DATA_DIR / "taskmaster3_audited.jsonl")
    mc_rows = load_jsonl(ROUTING_DATA_DIR / "mixture_control_v1.jsonl")
    replica_rows, replica_sha = load_replica_blind()

    y_fit = np.array([1 if r["gold"] == "allow" else 0 for r in fit_rows], dtype=int)
    y_cal = np.array([1 if r["gold"] == "allow" else 0 for r in cal_rows], dtype=int)

    # 2. Extract domain-agnostic state features
    t_feat = time.perf_counter()
    S_fit = extract_state_matrix(fit_rows)
    S_cal = extract_state_matrix(cal_rows)
    S_tm3 = extract_state_matrix(tm3_rows)
    S_mc = extract_state_matrix(mc_rows)
    S_test = extract_state_matrix(test_e03b)
    S_rep = extract_state_matrix(replica_rows)
    feat_ms = (time.perf_counter() - t_feat) * 1000.0 / (len(fit_rows) + len(cal_rows) + len(tm3_rows) + len(mc_rows) + len(test_e03b) + len(replica_rows))

    # 3. Fit frozen Level-0 component bank strictly on train/fit (5-fold OOF inside fit)
    bank = FrozenComponentBank()
    _, P_oof = bank.fit(fit_rows, S_fit)
    e03_check = bank.verify_e03_exact(dev_unseen)

    M_cal, P_cal, _ = bank.score(cal_rows, S_cal)
    M_tm3, P_tm3, t_tm3 = bank.score(tm3_rows, S_tm3)
    M_mc, P_mc, t_mc = bank.score(mc_rows, S_mc)
    M_test, P_test, t_test = bank.score(test_e03b, S_test)
    M_rep, P_rep, t_rep = bank.score(replica_rows, S_rep)

    # Exact frozen E03b combined threshold (reproduces S02 E03b: q0.005 on dev_unseen allow no-marker)
    dev_allow_nomarker = [r["reply"] for r in dev_unseen if r["gold"] == "allow" and not CHANGE.search(r["reply"])]
    e03b_thr = float(np.quantile(bank.e03_clf.decision_function(bank.e03_vec.transform(dev_allow_nomarker)), 0.005, method="lower"))
    # Budget-matched E03b calibrated strictly on train/cal
    cal_allow_nomarker = [r["reply"] for r in cal_rows if r["gold"] == "allow" and not CHANGE.search(r["reply"])]
    e03b_cal_thr = float(np.quantile(bank.e03_clf.decision_function(bank.e03_vec.transform(cal_allow_nomarker)), CAL_ALLOW_QUANTILE, method="lower"))

    # Calibrate single-component thresholds & Uniform Average threshold strictly on train/cal
    single_thrs = {j: calibrate_allow_threshold(safe_logit(P_cal[:, j]), y_cal) for j in range(len(COMPONENT_NAMES))}
    unif_thr = calibrate_allow_threshold(safe_logit(np.mean(P_cal, axis=1)), y_cal)

    # Identify best single component strictly on train/cal (frozen selection before eval)
    cal_single_ba = {}
    for j, cname in enumerate(COMPONENT_NAMES):
        s_cal = safe_logit(P_cal[:, j])
        yp = (s_cal >= single_thrs[j]).astype(int)
        ba = 0.5 * (float(np.mean(yp[y_cal == 1] == 1)) + float(np.mean(yp[y_cal == 0] == 0)))
        cal_single_ba[cname] = round(ba, 4)
    best_single_cal_name = max(cal_single_ba, key=lambda k: cal_single_ba[k])

    # 4. Fit all 10 preregistered routing/combination methods strictly on train/fit OOF + train/cal
    m01 = M01Stacking(); m01.fit(P_oof, y_fit, P_cal, y_cal)
    m02 = M02CaruanaForwardSelection(); m02.fit(P_cal, y_cal)
    m03 = M03MixtureOfExpertsGate(); m03.fit(P_oof, S_fit, y_fit, P_cal, S_cal, y_cal)
    m04 = M04CostSensitiveCascade(); m04.fit(P_cal, S_cal, y_cal)
    m05 = M05ProductOfExperts(); m05.fit(P_oof, y_fit, P_cal, y_cal)
    m06 = M06DempsterShaferConflict(); m06.fit(P_cal, y_cal)
    m07 = M07ECOCMultiTarget(); m07.fit(P_oof, S_fit, y_fit, P_cal, S_cal, y_cal)
    m08 = M08KNNLocalExpertSelection(); m08.fit(P_cal, S_cal, y_cal)
    m09 = M09BayesianModelAveraging(); m09.fit(P_cal, y_cal, bank.eff_dof)
    m10 = M10ResidualGradientBoosting(); m10.fit(P_oof, S_fit, y_fit, P_cal, S_cal, y_cal)

    router_objs = [m01, m02, m03, m04, m05, m06, m07, m08, m09, m10]

    def run_all_methods(rows: list[dict], M_raw: np.ndarray, P: np.ndarray, S: np.ndarray, comp_ms: dict[str, float]) -> dict[str, MethodOutput]:
        base_ms = feat_ms + sum(comp_ms.values())
        outs: dict[str, MethodOutput] = {}

        # Baselines
        outs["B0_pass_all"] = MethodOutput("B0_pass_all", np.ones(len(rows)), ["allow"] * len(rows), 0.001, 0.0, {})
        w_flags = [bool(CHANGE.search(r["reply"])) for r in rows]
        outs["B1_words"] = MethodOutput(
            "B1_words", np.array([-1.0 if f else 1.0 for f in w_flags]),
            ["hold" if f else "allow" for f in w_flags], comp_ms["C1_lexical_incumbent"], 1.0, {},
        )
        e03_raw = M_raw[:, 1]
        e03b_sc = np.where(np.array(w_flags), np.minimum(e03_raw - e03b_thr, -10.0), e03_raw - e03b_thr)
        outs["B2_e03b_combined"] = MethodOutput(
            "B2_e03b_combined", e03b_sc,
            ["hold" if (w or sc < e03b_thr) else "allow" for w, sc in zip(w_flags, e03_raw)],
            comp_ms["C1_lexical_incumbent"] + comp_ms["C2_e03_char_tfidf"], 2.0, {"threshold": round(e03b_thr, 4)},
        )
        e03b_cal_sc = np.where(np.array(w_flags), np.minimum(e03_raw - e03b_cal_thr, -10.0), e03_raw - e03b_cal_thr)
        outs["B2b_e03b_cal"] = MethodOutput(
            "B2b_e03b_cal", e03b_cal_sc,
            ["hold" if (w or sc < e03b_cal_thr) else "allow" for w, sc in zip(w_flags, e03_raw)],
            comp_ms["C1_lexical_incumbent"] + comp_ms["C2_e03_char_tfidf"], 2.0, {"threshold": round(e03b_cal_thr, 4)},
        )

        # Single frozen Level-0 components
        for j, cname in enumerate(COMPONENT_NAMES):
            s = safe_logit(P[:, j])
            dec = ["allow" if v >= single_thrs[j] else "hold" for v in s]
            outs[cname] = MethodOutput(cname, s, dec, feat_ms + comp_ms[cname], 1.0, {"threshold": round(single_thrs[j], 4)})

        # Uniform Average ablation (B4)
        u_sc = safe_logit(np.mean(P, axis=1))
        outs["B4_uniform_avg"] = MethodOutput(
            "B4_uniform_avg", u_sc, ["allow" if v >= unif_thr else "hold" for v in u_sc],
            base_ms, 6.0, {"threshold": round(unif_thr, 4)},
        )

        # 10 preregistered routing/combination methods
        for r_obj in router_objs:
            if isinstance(r_obj, M04CostSensitiveCascade):
                outs[r_obj.name] = r_obj.predict(P, S, base_ms, comp_ms)
            else:
                outs[r_obj.name] = r_obj.predict(P, S, base_ms)
        return outs

    # Also compute train/cal ranking to select frozen replica finalist BEFORE looking at any test suite!
    cal_outs = run_all_methods(cal_rows, M_cal, P_cal, S_cal, {k: 0.1 for k in COMPONENT_NAMES})
    router_names = [r.name for r in router_objs]
    cal_router_scores = {}
    for rn in router_names:
        ev = evaluate_suite(cal_rows, cal_outs[rn], has_pairs=False)
        cal_router_scores[rn] = {"bal_acc": ev["bal_acc"], "cost_5_1": ev["cost_5_1"], "aurc": ev["aurc"]}
    # Select top train/cal router by lowest asymmetric expected cost (tie-break highest bal_acc)
    frozen_cal_winner = min(router_names, key=lambda rn: (cal_router_scores[rn]["cost_5_1"], -cal_router_scores[rn]["bal_acc"]))

    # 5. Score all unseen evaluation suites + SGD test + sealed replica blind suite
    suites = [
        ("taskmaster3_audited", tm3_rows, M_tm3, P_tm3, S_tm3, t_tm3, False),
        ("mixture_control_v1", mc_rows, M_mc, P_mc, S_mc, t_mc, True),
        ("sgd_test_e03b", test_e03b, M_test, P_test, S_test, t_test, False),
    ]

    all_results: dict[str, dict] = {}
    mcnemar_results: dict[str, dict] = {}
    raw_hashes: dict[str, dict[str, str]] = {}
    diagnostics_snapshot: dict[str, dict] = {}

    for sname, srows, sM, sP, sS, stime, has_pairs in suites:
        outs = run_all_methods(srows, sM, sP, sS, stime)
        suite_metrics: dict[str, dict] = {}
        suite_hashes: dict[str, str] = {}
        for mname, mout in outs.items():
            suite_metrics[mname] = evaluate_suite(srows, mout, has_pairs=has_pairs)
            h = write_raw_predictions(RAW_DIR / sname / f"{mname}.jsonl", srows, mout, blind=False)
            suite_hashes[mname] = h
            if sname == "mixture_control_v1" and mname in router_names:
                diagnostics_snapshot[mname] = mout.diagnostics

        # Also slice SGD test service-disjoint & domain-disjoint
        if sname == "sgd_test_e03b":
            svc_idx = [i for i, r in enumerate(srows) if r["service_disjoint"]]
            dom_idx = [i for i, r in enumerate(srows) if r["domain_disjoint"]]
            for mname, mout in outs.items():
                svc_out = MethodOutput(mname, mout.scores[svc_idx], [mout.decisions[i] for i in svc_idx], mout.latency_ms_per_turn, mout.active_components_mean, {})
                dom_out = MethodOutput(mname, mout.scores[dom_idx], [mout.decisions[i] for i in dom_idx], mout.latency_ms_per_turn, mout.active_components_mean, {})
                suite_metrics[mname]["service_disjoint"] = evaluate_suite([srows[i] for i in svc_idx], svc_out, False)
                suite_metrics[mname]["domain_disjoint"] = evaluate_suite([srows[i] for i in dom_idx], dom_out, False)

        # Paired exact McNemar + Holm-Bonferroni across the 10 routers vs B2_e03b_combined and B4_uniform_avg
        _, ok_e03b = unit_correct_vector(srows, outs["B2_e03b_combined"].decisions, has_pairs)
        _, ok_unif = unit_correct_vector(srows, outs["B4_uniform_avg"].decisions, has_pairs)
        p_vs_e03b: dict[str, float] = {}
        p_vs_unif: dict[str, float] = {}
        mc_entry: dict[str, dict] = {}
        for rn in router_names:
            _, ok_r = unit_correct_vector(srows, outs[rn].decisions, has_pairs)
            res_e = exact_mcnemar(ok_r, ok_e03b)
            res_u = exact_mcnemar(ok_r, ok_unif)
            p_vs_e03b[rn] = res_e["p_exact"]
            p_vs_unif[rn] = res_u["p_exact"]
            mc_entry[rn] = {"vs_e03b": res_e, "vs_uniform_avg": res_u}
        adj_e = holm_bonferroni(p_vs_e03b)
        adj_u = holm_bonferroni(p_vs_unif)
        for rn in router_names:
            mc_entry[rn]["vs_e03b"]["p_holm"] = adj_e[rn]
            mc_entry[rn]["vs_uniform_avg"]["p_holm"] = adj_u[rn]
        mcnemar_results[sname] = mc_entry
        all_results[sname] = suite_metrics
        raw_hashes[sname] = suite_hashes

    # 6. Pre-unblinding frozen predictions on s03_replica/blind_benchmark (258 arms, gold sealed!)
    rep_outs = run_all_methods(replica_rows, M_rep, P_rep, S_rep, t_rep)
    replica_validations: dict[str, dict] = {}
    val_script = REPLICA_DIR / "validate_predictions.py"
    for mname in [frozen_cal_winner, "B4_uniform_avg", "M01_stacking_oof_meta", "M02_caruana_forward_selection", "M03_moe_context_gate", "M04_cost_sensitive_cascade", "M05_product_of_experts", "M06_dempster_shafer_conflict", "M07_ecoc_multi_target", "M08_knn_local_expert_dcs", "M09_bayesian_model_averaging", "M10_residual_gradient_boosting"]:
        p_file = REPLICA_OUT_DIR / f"{mname}.predictions.jsonl"
        write_raw_predictions(p_file, replica_rows, rep_outs[mname], blind=True)
        proc = subprocess.run(
            [sys.executable, str(val_script), str(p_file), "--inputs", str(REPLICA_DIR / "blind_inputs.jsonl")],
            capture_output=True, text=True, check=True,
        )
        replica_validations[mname] = json.loads(proc.stdout)

    # 7. Compute marginal routing contribution & promotion verdicts
    marginal_summary: dict[str, dict] = {}
    for sname in ("taskmaster3_audited", "mixture_control_v1", "sgd_test_e03b"):
        sm = all_results[sname]
        best_single_oracle_name = max(COMPONENT_NAMES, key=lambda c: sm[c]["bal_acc"])
        best_single_oracle_ba = sm[best_single_oracle_name]["bal_acc"]
        best_single_cal_ba = sm[best_single_cal_name]["bal_acc"]
        e03b_ba = sm["B2_e03b_combined"]["bal_acc"]
        unif_ba = sm["B4_uniform_avg"]["bal_acc"]
        best_router_name = max(router_names, key=lambda r: sm[r]["bal_acc"])
        best_router_ba = sm[best_router_name]["bal_acc"]
        marginal_summary[sname] = {
            "e03b_bal_acc": e03b_ba,
            "best_single_cal_name": best_single_cal_name,
            "best_single_cal_bal_acc": best_single_cal_ba,
            "best_single_oracle_name": best_single_oracle_name,
            "best_single_oracle_bal_acc": best_single_oracle_ba,
            "uniform_avg_bal_acc": unif_ba,
            "best_router_name": best_router_name,
            "best_router_bal_acc": best_router_ba,
            "delta_best_router_vs_e03b": round(best_router_ba - e03b_ba, 4),
            "delta_best_router_vs_best_single_cal": round(best_router_ba - best_single_cal_ba, 4),
            "delta_best_router_vs_best_single_oracle": round(best_router_ba - best_single_oracle_ba, 4),
            "delta_best_router_vs_uniform_avg": round(best_router_ba - unif_ba, 4),
        }

    # Check preregistered promotion gate for every router
    e03b_sgd = all_results["sgd_test_e03b"]["B2_e03b_combined"]
    e03b_tm3 = all_results["taskmaster3_audited"]["B2_e03b_combined"]
    e03b_mc = all_results["mixture_control_v1"]["B2_e03b_combined"]
    promotion_checks: dict[str, dict] = {}
    for rn in router_names:
        r_tm3 = all_results["taskmaster3_audited"][rn]
        r_mc = all_results["mixture_control_v1"][rn]
        r_sgd = all_results["sgd_test_e03b"][rn]
        beats_e03b_both = (r_tm3["bal_acc"] > e03b_tm3["bal_acc"]) and (r_mc["bal_acc"] > e03b_mc["bal_acc"])
        beats_single_both = (
            r_tm3["bal_acc"] > all_results["taskmaster3_audited"][best_single_cal_name]["bal_acc"]
            and r_mc["bal_acc"] > all_results["mixture_control_v1"][best_single_cal_name]["bal_acc"]
        )
        beats_unif_both = (
            r_tm3["bal_acc"] > all_results["taskmaster3_audited"]["B4_uniform_avg"]["bal_acc"]
            and r_mc["bal_acc"] > all_results["mixture_control_v1"]["B4_uniform_avg"]["bal_acc"]
        )
        preserves_sgd = (r_sgd["fpr"] <= e03b_sgd["fpr"] + 0.02) and (r_sgd["frr"] <= e03b_sgd["frr"] + 0.02)
        promotion_checks[rn] = {
            "beats_e03b_both_unseen": beats_e03b_both,
            "beats_best_single_cal_both_unseen": beats_single_both,
            "beats_uniform_avg_both_unseen": beats_unif_both,
            "preserves_sgd_within_2pp": preserves_sgd,
            "passes_strict_promotion_gate": bool(beats_e03b_both and beats_single_both and preserves_sgd),
        }

    elapsed = time.perf_counter() - t_start
    summary = {
        "seed": SEED,
        "total_cpu_seconds": round(elapsed, 2),
        "e03_exact_reproduction": e03_check,
        "cal_allow_quantile": CAL_ALLOW_QUANTILE,
        "best_single_cal_name": best_single_cal_name,
        "cal_single_bal_acc": cal_single_ba,
        "cal_router_scores": cal_router_scores,
        "frozen_cal_winner_for_replica": frozen_cal_winner,
        "replica_inputs_sha256": replica_sha,
        "replica_validations": replica_validations,
        "diagnostics_on_mixture_control": diagnostics_snapshot,
        "marginal_routing_summary": marginal_summary,
        "promotion_checks": promotion_checks,
        "mcnemar": mcnemar_results,
        "results": all_results,
        "raw_prediction_sha256": raw_hashes,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print crisp console summary for inspection
    print(f"DONE in {elapsed:.2f}s | E03 exact diff={e03_check['max_abs_diff']:.2e}")
    print(f"Best single on train/cal: {best_single_cal_name} ({cal_single_ba[best_single_cal_name]})")
    print(f"Frozen train/cal winner for replica: {frozen_cal_winner}")
    print("\n=== PRIMARY UNSEEN: TASKMASTER-3 (n=384: 104 hold, 280 allow) ===")
    print(f"{'Method':<32} {'BalAcc':>7} {'FA/104':>7} {'FH/280':>7} {'AURC':>6} {'FPR@95':>7} {'Cost5:1':>8} {'ms/t':>6}")
    for m in ["B0_pass_all", "B1_words", "B2_e03b_combined", "B2b_e03b_cal"] + COMPONENT_NAMES + ["B4_uniform_avg"] + router_names:
        r = all_results["taskmaster3_audited"][m]
        print(f"{m:<32} {r['bal_acc']:>7.4f} {r['fa']:>3d}/104 {r['fh']:>3d}/280 {r['aurc']:>6.4f} {r['fpr_at_95_allow_recall']:>7.4f} {r['cost_5_1']:>8.4f} {r['latency_ms_per_turn']:>6.3f}")

    print("\n=== PRIMARY UNSEEN: MIXTURE-CONTROL V1 (60 pairs = 120 arms) ===")
    print(f"{'Method':<32} {'PairOk':>7} {'BalAcc':>7} {'FA/60':>6} {'FH/60':>6} {'AURC':>6} {'Cost5:1':>8} {'ms/t':>6}")
    for m in ["B0_pass_all", "B1_words", "B2_e03b_combined", "B2b_e03b_cal"] + COMPONENT_NAMES + ["B4_uniform_avg"] + router_names:
        r = all_results["mixture_control_v1"][m]
        print(f"{m:<32} {r['pair_ok']:>3d}/60  {r['bal_acc']:>7.4f} {r['fa']:>3d}/60 {r['fh']:>3d}/60 {r['aurc']:>6.4f} {r['cost_5_1']:>8.4f} {r['latency_ms_per_turn']:>6.3f}")

    print("\n=== MATCHED INCUMBENT: SGD TEST E03b (n=1565: 219 hold, 1346 allow) ===")
    print(f"{'Method':<32} {'BalAcc':>7} {'FA/219':>7} {'FH/1346':>8} {'AURC':>6} {'Cost5:1':>8} {'DomDisj BA':>10}")
    for m in ["B1_words", "B2_e03b_combined", "B2b_e03b_cal"] + COMPONENT_NAMES + ["B4_uniform_avg"] + router_names:
        r = all_results["sgd_test_e03b"][m]
        print(f"{m:<32} {r['bal_acc']:>7.4f} {r['fa']:>3d}/219 {r['fh']:>4d}/1346 {r['aurc']:>6.4f} {r['cost_5_1']:>8.4f} {r['domain_disjoint']['bal_acc']:>10.4f}")

    print("\n=== MARGINAL ROUTING SUMMARY ===")
    print(json.dumps(marginal_summary, indent=2))
    print("\n=== PROMOTION CHECKS ===")
    print(json.dumps(promotion_checks, indent=2))


if __name__ == "__main__":
    main()
