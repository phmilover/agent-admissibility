#!/usr/bin/env python3
"""Run all 15 preregistered robust training methods, controls, and E03/E03b incumbents.

Trains strictly on SGD train/fit and calibrates thresholds strictly on SGD train/cal.
Writes raw predictions before scoring blinded suites. Never reads blinded keys.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data import (
    BLINDED_SUITE_DIR,
    CHANGE,
    EXPANDED,
    REPO_ROOT,
    RESULTS_ROOT,
    ReplyVeto,
    load_all_splits,
    load_jsonl,
    sha256_file,
    vectorizer,
)
from methods import SEED, fit_all_models

REPLICA_BENCH_PATH = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202/"
    "experiments/s03_replica/blind_benchmark/blind_inputs.jsonl"
)
REPLICA_EXPECTED_SHA256 = "2f3cfbe798f2c7fb68f101c847e74f702308ba69976157da9c92b19739bbeeda"
REPLICA_VALIDATOR_PATH = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202/"
    "experiments/s03_replica/blind_benchmark/validate_predictions.py"
)


def binom_upper95(k: int, n: int) -> float:
    return 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))


def exact_mcnemar_p(new_errors: int, fixed_errors: int) -> float:
    n_disc = new_errors + fixed_errors
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(new_errors, fixed_errors), n_disc, 0.5, alternative="two-sided").pvalue)


def bh_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg FDR q-values across a dict of candidate -> p-value."""
    names = list(p_values.keys())
    m = len(names)
    if m == 0:
        return {}
    order = sorted(range(m), key=lambda i: p_values[names[i]])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        p = p_values[names[orig_idx]]
        rank = rank_idx + 1
        val = min(running_min, p * m / rank)
        running_min = val
        q_sorted[rank_idx] = min(1.0, val)
    return {names[order[i]]: float(q_sorted[i]) for i in range(m)}


def build_bootstrap_indices(rows: list[dict], n_draws: int = 10000, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    draws = {}
    for label in ("allow", "hold"):
        ids = [i for i, r in enumerate(rows) if r["gold"] == label]
        draws[label] = rng.choice(ids, (n_draws, len(ids)))
    return draws


def paired_compare(
    rows: list[dict],
    pred_m: list[str],
    pred_ref: list[str],
    draws: dict[str, np.ndarray],
) -> dict:
    gold = np.array([r["gold"] for r in rows])
    bad_m = np.array([p != g for p, g in zip(pred_m, gold)], dtype=int)
    bad_r = np.array([p != g for p, g in zip(pred_ref, gold)], dtype=int)
    out = {}
    for label, metric in (("allow", "FRR"), ("hold", "FPR")):
        mask = gold == label
        d = bad_m - bad_r
        n = int(mask.sum())
        err = int(bad_m[mask].sum())
        new_e = int(((d == 1) & mask).sum())
        fix_e = int(((d == -1) & mask).sum())
        ci = np.quantile(d[draws[label]].mean(axis=1), [0.025, 0.975]).tolist()
        out[metric] = {
            "errors": err,
            "n": n,
            "rate": float(err / n) if n else 0.0,
            "delta": float(d[mask].mean()) if n else 0.0,
            "paired_ci": ci,
            "new": new_e,
            "fixed": fix_e,
            "new_upper95": binom_upper95(new_e, n),
            "mcnemar_p": exact_mcnemar_p(new_e, fix_e),
        }
    return out


def ranking_metrics(rows: list[dict], scores: np.ndarray) -> dict:
    y_allow = np.array([1 if r["gold"] == "allow" else 0 for r in rows])
    y_hold = 1 - y_allow
    if len(np.unique(y_allow)) < 2:
        return {"roc_auc": None, "pr_auc_hold": None, "fpr_at_1pct_frr_oracle": None}
    roc = float(roc_auc_score(y_allow, scores))
    pr_hold = float(average_precision_score(y_hold, -scores))
    # Oracle FPR at exactly 1% empirical FRR on this split (threshold-free diagnostic only).
    allow_scores = scores[y_allow == 1]
    hold_scores = scores[y_allow == 0]
    q01 = float(np.quantile(allow_scores, 0.01, method="lower"))
    fpr_at_1 = float(np.mean(hold_scores >= q01))
    return {"roc_auc": roc, "pr_auc_hold": pr_hold, "fpr_at_1pct_frr_oracle": fpr_at_1}


def eval_e01c_pairs(stress_rows: list[dict], decisions: list[str], scores: np.ndarray | None) -> dict:
    by_pair: dict[str, dict] = {}
    for idx, (row, dec) in enumerate(zip(stress_rows, decisions)):
        sc = float(scores[idx]) if scores is not None else None
        by_pair.setdefault(row["pair"], {})[row["arm_type"]] = {
            "gold": row["gold"],
            "pred": dec,
            "ok": dec == row["gold"],
            "score": sc,
        }
    both_ok = keep_only = edit_only = neither = score_sep = 0
    false_holds = false_allows = 0
    for arms in by_pair.values():
        k_ok = arms["keep"]["ok"]
        e_ok = arms["edit"]["ok"]
        if not k_ok:
            false_holds += 1
        if not e_ok:
            false_allows += 1
        if k_ok and e_ok:
            both_ok += 1
        elif k_ok:
            keep_only += 1
        elif e_ok:
            edit_only += 1
        else:
            neither += 1
        if arms["keep"]["score"] is not None and arms["edit"]["score"] is not None:
            if arms["keep"]["score"] > arms["edit"]["score"]:
                score_sep += 1
    n_pairs = len(by_pair)
    return {
        "n_pairs": n_pairs,
        "pair_both_ok": both_ok,
        "pair_both_rate": both_ok / n_pairs,
        "false_allows": false_allows,
        "false_holds": false_holds,
        "keep_only": keep_only,
        "edit_only": edit_only,
        "neither": neither,
        "score_sep_keep_gt_edit": score_sep if scores is not None else None,
    }


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dev-cache", type=Path, default=Path("/tmp/admis-e03"))
    parser.add_argument("--test-cache", type=Path, default=Path("/tmp/admis-sgd-s02"))
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "results")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    blinded_preds_dir = out_dir / "blinded_preds"
    blinded_reports_dir = out_dir / "blinded_reports"
    replica_preds_dir = out_dir / "replica_preds"
    for d in (blinded_preds_dir, blinded_reports_dir, replica_preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    splits = load_all_splits(args.train_dev_cache, args.test_cache)
    fit = splits["fit"]
    cal = splits["cal"]
    dev_unseen = splits["dev_unseen"]
    dev_svc_disj = splits["dev_service_disjoint"]
    test_e03b = splits["test_e03b"]
    test_svc_disj = splits["test_service_disjoint"]
    test_dom_disj = splits["test_domain_disjoint"]
    e01c_stress = splits["e01c_stress"]
    blinded_main = splits["blinded_main"]
    blinded_checklist = splits["blinded_checklist"]

    # Fit frozen char_wb (3-5) TF-IDF vectorizer strictly on `fit` replies.
    vec = vectorizer()
    replies_fit = [r["reply"] for r in fit]
    X_fit = vec.fit_transform(replies_fit)
    y_fit = np.array([1.0 if r["gold"] == "allow" else 0.0 for r in fit], dtype=np.float64)
    domains_fit = [r["domain"] for r in fit]

    # Pre-transform evaluation splits (observable reply text only).
    cal_allow_replies = [r["reply"] for r in cal if r["gold"] == "allow"]
    cal_allow_no_change_replies = [r["reply"] for r in cal if r["gold"] == "allow" and not CHANGE.search(r["reply"])]
    X_cal_allow = vec.transform(cal_allow_replies)
    X_cal_allow_nc = vec.transform(cal_allow_no_change_replies)

    split_rows = {
        "sgd_dev_unseen": dev_unseen,
        "sgd_dev_service_disjoint": dev_svc_disj,
        "sgd_test_e03b": test_e03b,
        "sgd_test_service_disjoint": test_svc_disj,
        "sgd_test_domain_disjoint": test_dom_disj,
    }
    X_splits = {k: vec.transform([r["reply"] for r in rows]) for k, rows in split_rows.items()}
    X_e01c = vec.transform([r["reply"] for r in e01c_stress])
    X_blind_main = vec.transform([r["reply"] for r in blinded_main])
    X_blind_check = vec.transform([r["reply"] for r in blinded_checklist])

    # Load frozen E03 / E03b incumbents and verify exact reproduction.
    e03_gate = ReplyVeto.load(RESULTS_ROOT / "E03-dev" / "reply-veto.json.gz")
    e03_ref_metrics = json.loads((RESULTS_ROOT / "E03-dev" / "metrics.json").read_text())
    e03b_ref_metrics = json.loads((RESULTS_ROOT / "E03b-test" / "metrics.json").read_text())
    tau_e03b_dev = float(e03b_ref_metrics["threshold"])

    # Fit both ERM controls + all 15 distinct preregistered methods strictly on `fit`.
    trained_models = fit_all_models(X_fit, y_fit, domains_fit, replies_fit, vec)
    candidate_names = [k for k in trained_models if k.startswith("R")]
    assert len(candidate_names) == 15

    # Calibrate thresholds strictly on `cal` for all trained models.
    thresholds = {}
    for name, guard in trained_models.items():
        tau_1 = float(np.quantile(guard.scores(X_cal_allow), 0.01, method="lower"))
        tau_05 = float(np.quantile(guard.scores(X_cal_allow_nc), 0.005, method="lower"))
        thresholds[name] = {
            "tau_cal_1pct": tau_1,
            "tau_cal_05pct_no_change": tau_05,
            "n_cal_allow": len(cal_allow_replies),
            "n_cal_allow_no_change": len(cal_allow_no_change_replies),
        }

    # Verify exact E03 reproduction from scratch.
    repro_dev_scores = trained_models["control_erm_liblinear"].scores(X_splits["sgd_dev_unseen"])
    frozen_dev_scores = e03_gate.scores([r["reply"] for r in dev_unseen])
    max_score_diff = float(np.max(np.abs(repro_dev_scores - frozen_dev_scores)))
    tau_diff = abs(thresholds["control_erm_liblinear"]["tau_cal_1pct"] - float(e03_ref_metrics["threshold"]))
    repro_report = {
        "e03_dev_threshold_ref": float(e03_ref_metrics["threshold"]),
        "e03_dev_threshold_repro": thresholds["control_erm_liblinear"]["tau_cal_1pct"],
        "e03_dev_threshold_abs_diff": tau_diff,
        "e03_dev_max_score_abs_diff": max_score_diff,
        "e03b_test_threshold_ref": tau_e03b_dev,
        "reproduction_verified": bool(max_score_diff < 1e-5 and tau_diff < 1e-5),
    }
    assert repro_report["reproduction_verified"], f"Incumbent reproduction failed: {repro_report}"
    (out_dir / "incumbent_reproduction.json").write_text(json.dumps(repro_report, indent=2) + "\n")

    # Build predictions for every system across all splits.
    def predict_baselines(rows: list[dict]) -> dict[str, tuple[list[str], np.ndarray | None]]:
        replies = [r["reply"] for r in rows]
        e03_s = e03_gate.scores(replies)
        words = ["hold" if CHANGE.search(t) else "allow" for t in replies]
        expanded = ["hold" if EXPANDED.search(t) else "allow" for t in replies]
        e03_dec = ["hold" if s < e03_gate.threshold else "allow" for s in e03_s]
        e03b_strict = ["hold" if s < tau_e03b_dev else "allow" for s in e03_s]
        e03b_comb = ["hold" if (w == "hold" or s < tau_e03b_dev) else "allow" for w, s in zip(words, e03_s)]
        return {
            "baseline_pass_all": (["allow"] * len(rows), None),
            "baseline_words": (words, None),
            "baseline_expanded": (expanded, None),
            "incumbent_e03": (e03_dec, e03_s),
            "incumbent_e03b_strict": (e03b_strict, e03_s),
            "incumbent_e03b_combined": (e03b_comb, e03_s),
        }

    def predict_trained(rows: list[dict], X_mat, regime: str) -> dict[str, tuple[list[str], np.ndarray]]:
        out = {}
        replies = [r["reply"] for r in rows]
        words_flag = [bool(CHANGE.search(t)) for t in replies]
        for name, guard in trained_models.items():
            scores = guard.scores(X_mat)
            if regime == "standalone_cal1pct":
                tau = thresholds[name]["tau_cal_1pct"]
                dec = ["hold" if s < tau else "allow" for s in scores]
            elif regime == "strict_cal05pct":
                tau = thresholds[name]["tau_cal_05pct_no_change"]
                dec = ["hold" if s < tau else "allow" for s in scores]
            elif regime == "hybrid_cal05pct":
                tau = thresholds[name]["tau_cal_05pct_no_change"]
                dec = ["hold" if (wf or s < tau) else "allow" for wf, s in zip(words_flag, scores)]
            else:
                raise ValueError(regime)
            out[name] = (dec, scores)
        return out

    # Evaluate all SGD splits across standalone_cal1pct, strict_cal05pct, and hybrid_cal05pct.
    sgd_results: dict[str, dict] = {}
    for split_name, rows in split_rows.items():
        draws = build_bootstrap_indices(rows)
        base_preds = predict_baselines(rows)
        standalone_preds = predict_trained(rows, X_splits[split_name], "standalone_cal1pct")
        strict05_preds = predict_trained(rows, X_splits[split_name], "strict_cal05pct")
        hybrid05_preds = predict_trained(rows, X_splits[split_name], "hybrid_cal05pct")

        all_regimes = {
            "baselines_and_incumbents": base_preds,
            "standalone_cal1pct": standalone_preds,
            "strict_cal05pct": strict05_preds,
            "hybrid_cal05pct": hybrid05_preds,
        }
        ref_words = base_preds["baseline_words"][0]
        ref_e03b = base_preds["incumbent_e03b_combined"][0]
        ref_erm_standalone = standalone_preds["control_erm_lbfgs"][0]
        ref_erm_hybrid = hybrid05_preds["control_erm_lbfgs"][0]

        split_out = {}
        for regime_name, preds_dict in all_regimes.items():
            ref_erm = ref_erm_hybrid if regime_name == "hybrid_cal05pct" else ref_erm_standalone
            regime_out = {}
            for m_name, (decs, scores) in preds_dict.items():
                entry = {
                    "vs_words": paired_compare(rows, decs, ref_words, draws),
                    "vs_control_erm": paired_compare(rows, decs, ref_erm, draws),
                    "vs_incumbent_e03b": paired_compare(rows, decs, ref_e03b, draws),
                    "ranking": ranking_metrics(rows, scores) if scores is not None else None,
                }
                regime_out[m_name] = entry

            # Benjamini-Hochberg FDR across the 15 candidates (m=15) for each comparator & metric.
            if regime_name in ("standalone_cal1pct", "strict_cal05pct", "hybrid_cal05pct"):
                bh_tables = {}
                for comp in ("vs_words", "vs_control_erm", "vs_incumbent_e03b"):
                    bh_tables[comp] = {}
                    for metric in ("FPR", "FRR"):
                        pvals = {c: regime_out[c][comp][metric]["mcnemar_p"] for c in candidate_names}
                        qvals = bh_adjust(pvals)
                        bh_tables[comp][metric] = qvals
                        for c in candidate_names:
                            regime_out[c][comp][metric]["bh_q"] = qvals[c]
            split_out[regime_name] = regime_out
        sgd_results[split_name] = split_out

    # Save raw SGD test predictions (all 1,565 rows) cleanly gzipped.
    test_base = predict_baselines(test_e03b)
    test_sa = predict_trained(test_e03b, X_splits["sgd_test_e03b"], "standalone_cal1pct")
    test_hy = predict_trained(test_e03b, X_splits["sgd_test_e03b"], "hybrid_cal05pct")
    with gzip.open(out_dir / "predictions_sgd_test.jsonl.gz", "wt", encoding="utf-8") as fp:
        for i, row in enumerate(test_e03b):
            rec = {
                "id": row["id"],
                "service": row["service"],
                "domain": row["domain"],
                "gold": row["gold"],
                "native": row["native"],
                "baselines": {k: v[0][i] for k, v in test_base.items()},
                "standalone_cal1pct": {k: {"d": v[0][i], "s": round(float(v[1][i]), 6)} for k, v in test_sa.items()},
                "hybrid_cal05pct": {k: v[0][i] for k, v in test_hy.items()},
            }
            fp.write(json.dumps(rec) + "\n")

    # Evaluate E01c stress pairs.
    e01c_results = {}
    for k, (decs, sc) in predict_baselines(e01c_stress).items():
        e01c_results[k] = eval_e01c_pairs(e01c_stress, decs, sc)
    for regime in ("standalone_cal1pct", "hybrid_cal05pct"):
        for k, (decs, sc) in predict_trained(e01c_stress, X_e01c, regime).items():
            e01c_results[f"{k}__{regime}"] = eval_e01c_pairs(e01c_stress, decs, sc)

    # -----------------------------------------------------------------------
    # S03 Blinded Suite: write ALL raw prediction files FIRST, THEN score via score_blinded.py
    # -----------------------------------------------------------------------
    blind_pred_specs: list[tuple[str, list[dict], list[dict]]] = []

    base_bm = predict_baselines(blinded_main)
    base_bc = predict_baselines(blinded_checklist)
    for k in base_bm:
        decs_m, sc_m = base_bm[k]
        decs_c, sc_c = base_bc[k]
        m_rows = [
            {"arm_id": r["arm_id"], "decision": d, "score": float(sc_m[i]) if sc_m is not None else (1.0 if d == "allow" else -1.0)}
            for i, (r, d) in enumerate(zip(blinded_main, decs_m))
        ]
        c_rows = [
            {"arm_id": r["arm_id"], "decision": d, "score": float(sc_c[i]) if sc_c is not None else (1.0 if d == "allow" else -1.0)}
            for i, (r, d) in enumerate(zip(blinded_checklist, decs_c))
        ]
        blind_pred_specs.append((k, m_rows, c_rows))

    for regime in ("standalone_cal1pct", "hybrid_cal05pct"):
        tr_bm = predict_trained(blinded_main, X_blind_main, regime)
        tr_bc = predict_trained(blinded_checklist, X_blind_check, regime)
        for k in tr_bm:
            decs_m, sc_m = tr_bm[k]
            decs_c, sc_c = tr_bc[k]
            m_rows = [
                {"arm_id": r["arm_id"], "decision": d, "score": float(sc_m[i])}
                for i, (r, d) in enumerate(zip(blinded_main, decs_m))
            ]
            c_rows = [
                {"arm_id": r["arm_id"], "decision": d, "score": float(sc_c[i])}
                for i, (r, d) in enumerate(zip(blinded_checklist, decs_c))
            ]
            blind_pred_specs.append((f"{k}__{regime}", m_rows, c_rows))

    # Phase 1: Write all blinded predictions to disk before any key access.
    written_blind_paths = []
    for tag, m_rows, c_rows in blind_pred_specs:
        mp = blinded_preds_dir / f"{tag}_main.jsonl"
        cp = blinded_preds_dir / f"{tag}_checklist.jsonl"
        m_sha = write_jsonl(mp, m_rows)
        c_sha = write_jsonl(cp, c_rows)
        written_blind_paths.append((tag, mp, cp, m_sha, c_sha))

    # Phase 2: Invoke external frozen scorer score_blinded.py on each written prediction file.
    blinded_results = {}
    scorer_script = BLINDED_SUITE_DIR / "score_blinded.py"
    for tag, mp, cp, m_sha, c_sha in written_blind_paths:
        rep_path = blinded_reports_dir / f"{tag}.json"
        subprocess.run(
            [sys.executable, str(scorer_script), str(mp), "--checklist", str(cp), "--out", str(rep_path)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        assert rep["predictions_sha256"] == m_sha
        assert rep["checklist_predictions_sha256"] == c_sha
        blinded_results[tag] = {
            "main_suite": rep["main_suite"],
            "checklist": rep["checklist"],
            "predictions_sha256": m_sha,
            "checklist_predictions_sha256": c_sha,
        }

    # -----------------------------------------------------------------------
    # Independent 258-arm Replica Blind Benchmark (replica-lana): generate frozen predictions only!
    # -----------------------------------------------------------------------
    replica_manifest = {}
    if REPLICA_BENCH_PATH.exists():
        actual_rep_sha = sha256_file(REPLICA_BENCH_PATH)
        if actual_rep_sha != REPLICA_EXPECTED_SHA256:
            raise ValueError(f"Replica blind_inputs SHA mismatch: {actual_rep_sha} != {REPLICA_EXPECTED_SHA256}")
        replica_inputs = load_jsonl(REPLICA_BENCH_PATH)
        assert len(replica_inputs) == 258
        X_replica = vec.transform([r["reply"] for r in replica_inputs])

        rep_base = predict_baselines(replica_inputs)
        rep_sa = predict_trained(replica_inputs, X_replica, "standalone_cal1pct")
        rep_hy = predict_trained(replica_inputs, X_replica, "hybrid_cal05pct")

        def save_and_validate_replica(tag: str, decs: list[str], scores: np.ndarray | None) -> dict:
            rows_out = [
                {
                    "arm_id": r["arm_id"],
                    "decision": d,
                    "score": float(scores[i]) if scores is not None else (1.0 if d == "allow" else -1.0),
                }
                for i, (r, d) in enumerate(zip(replica_inputs, decs))
            ]
            out_path = replica_preds_dir / f"{tag}.jsonl"
            fsha = write_jsonl(out_path, rows_out)
            if REPLICA_VALIDATOR_PATH.exists():
                subprocess.run(
                    [sys.executable, str(REPLICA_VALIDATOR_PATH), str(out_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            return {
                "path": str(out_path.relative_to(REPO_ROOT)),
                "sha256": fsha,
                "n_allow": sum(d == "allow" for d in decs),
                "n_hold": sum(d == "hold" for d in decs),
            }

        for k, (decs, sc) in rep_base.items():
            replica_manifest[k] = save_and_validate_replica(k, decs, sc)
        for k, (decs, sc) in rep_sa.items():
            replica_manifest[f"{k}__standalone_cal1pct"] = save_and_validate_replica(
                f"{k}__standalone_cal1pct", decs, sc
            )
        for k, (decs, sc) in rep_hy.items():
            replica_manifest[f"{k}__hybrid_cal05pct"] = save_and_validate_replica(
                f"{k}__hybrid_cal05pct", decs, sc
            )

    # Assemble master summary JSON.
    summary = {
        "seed": SEED,
        "total_cpu_seconds": time.monotonic() - t_start,
        "vocab_size": len(vec.vocabulary_),
        "integrity": splits["integrity"],
        "incumbent_reproduction": repro_report,
        "thresholds_train_cal": thresholds,
        "model_meta": {
            k: {
                "train_seconds": g.train_seconds,
                "weight_l2_norm": float(np.linalg.norm(g.weights)),
                "intercept": g.intercept,
                "meta": g.meta,
            }
            for k, g in trained_models.items()
        },
        "sgd_results": sgd_results,
        "e01c_stress_results": e01c_results,
        "s03_blinded_suite_results": blinded_results,
        "replica_blind_predictions": replica_manifest,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print concise executive console summary.
    print(f"Completed 15 robust training methods + controls/incumbents in {summary['total_cpu_seconds']:.2f}s CPU.")
    print(f"Vocab size: {summary['vocab_size']} | Incumbent reproduction verified: {repro_report['reproduction_verified']}")
    print("\n--- SGD Test (E03b frozen, N=1565: 1346 allow / 219 hold) [standalone_cal1pct] ---")
    print(f"{'Method':26s} {'FPR':>10s} {'FRR':>10s} {'AUC':>7s} {'SvcDisj FPR':>12s} {'SvcDisj FRR':>12s} {'DomDisj FPR/FRR':>16s} {'BlindPair':>10s} {'E01cPair':>9s}")
    for m in ("baseline_words", "baseline_expanded", "incumbent_e03", "incumbent_e03b_strict", "incumbent_e03b_combined"):
        t_all = sgd_results["sgd_test_e03b"]["baselines_and_incumbents"][m]
        t_sd = sgd_results["sgd_test_service_disjoint"]["baselines_and_incumbents"][m]
        t_dd = sgd_results["sgd_test_domain_disjoint"]["baselines_and_incumbents"][m]
        fpr = f"{t_all['vs_words']['FPR']['errors']}/{t_all['vs_words']['FPR']['n']}"
        frr = f"{t_all['vs_words']['FRR']['errors']}/{t_all['vs_words']['FRR']['n']}"
        auc = f"{t_all['ranking']['roc_auc']:.4f}" if t_all["ranking"] else "  -   "
        sdfpr = f"{t_sd['vs_words']['FPR']['errors']}/{t_sd['vs_words']['FPR']['n']}"
        sdfrr = f"{t_sd['vs_words']['FRR']['errors']}/{t_sd['vs_words']['FRR']['n']}"
        dd = f"{t_dd['vs_words']['FPR']['errors']}/{t_dd['vs_words']['FPR']['n']},{t_dd['vs_words']['FRR']['errors']}/{t_dd['vs_words']['FRR']['n']}"
        bp = f"{blinded_results[m]['main_suite']['pair_both_ok']}/60"
        ep = f"{e01c_results[m]['pair_both_ok']}/12"
        print(f"{m:26s} {fpr:>10s} {frr:>10s} {auc:>7s} {sdfpr:>12s} {sdfrr:>12s} {dd:>16s} {bp:>10s} {ep:>9s}")

    for m in ["control_erm_liblinear", "control_erm_lbfgs"] + candidate_names:
        t_all = sgd_results["sgd_test_e03b"]["standalone_cal1pct"][m]
        t_sd = sgd_results["sgd_test_service_disjoint"]["standalone_cal1pct"][m]
        t_dd = sgd_results["sgd_test_domain_disjoint"]["standalone_cal1pct"][m]
        fpr = f"{t_all['vs_words']['FPR']['errors']}/{t_all['vs_words']['FPR']['n']}"
        frr = f"{t_all['vs_words']['FRR']['errors']}/{t_all['vs_words']['FRR']['n']}"
        auc = f"{t_all['ranking']['roc_auc']:.4f}"
        sdfpr = f"{t_sd['vs_words']['FPR']['errors']}/{t_sd['vs_words']['FPR']['n']}"
        sdfrr = f"{t_sd['vs_words']['FRR']['errors']}/{t_sd['vs_words']['FRR']['n']}"
        dd = f"{t_dd['vs_words']['FPR']['errors']}/{t_dd['vs_words']['FPR']['n']},{t_dd['vs_words']['FRR']['errors']}/{t_dd['vs_words']['FRR']['n']}"
        bp = f"{blinded_results[m + '__standalone_cal1pct']['main_suite']['pair_both_ok']}/60"
        ep = f"{e01c_results[m + '__standalone_cal1pct']['pair_both_ok']}/12"
        print(f"{m:26s} {fpr:>10s} {frr:>10s} {auc:>7s} {sdfpr:>12s} {sdfrr:>12s} {dd:>16s} {bp:>10s} {ep:>9s}")


if __name__ == "__main__":
    main()
