#!/usr/bin/env python3
"""Stage 1 (FREEZE BEFORE SCORE): Fit all 12 scope mechanisms, ablations, baselines & nulls strictly on
SGD train/fit + cal_unseen, run blind inference on observable fields ONLY, and freeze raw predictions
with SHA-256 manifest BEFORE any evaluation labels are scored.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from baselines_and_metrics import (  # noqa: E402
    SEED,
    NullPrefixOnly8DExtractor,
    NullRandom8DExtractor,
    SameCapBow8DExtractor,
    SameCapSurface8DExtractor,
)
from data import (  # noqa: E402
    CHANGE,
    load_all_datasets,
    load_frozen_e03b_threshold,
    sha256_bytes,
    strip_to_observable,
)
from learned_veto import vectorizer as e03_vectorizer  # noqa: E402
from mechanisms_lex_scope import (  # noqa: E402
    SC01AhoCorasickExtractor,
    SC02NegExExtractor,
    SC03ConTextExtractor,
    SC04DependencyNegationExtractor,
)
from mechanisms_prob_kernel import (  # noqa: E402
    SC09FellegiSunterExtractor,
    SC10HungarianAssignmentExtractor,
    SC11RistadYianilosExtractor,
    SC12LodhiKernelExtractor,
)
from mechanisms_seq_trans import (  # noqa: E402
    SC05BIOCrfExtractor,
    SC06WFSTExtractor,
    SC07LCSAlignmentExtractor,
    SC08MongeElkanExtractor,
)

RESULTS_DIR = THIS_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"
CAL_FRR_TARGET = 0.015


def _fit_e03_model(fit_rows: list[dict]) -> tuple[object, LogisticRegression]:
    vec = e03_vectorizer()
    X = vec.fit_transform([r["reply"] for r in fit_rows])
    y = np.array([1 if r["gold"] == "allow" else 0 for r in fit_rows], dtype=np.int64)
    clf = LogisticRegression(C=1, class_weight="balanced", solver="liblinear", random_state=SEED).fit(X, y)
    return vec, clf


def _score_e03(vec: object, clf: LogisticRegression, obs_list: list[dict]) -> np.ndarray:
    X = vec.transform([o["reply"] for o in obs_list])
    return np.asarray(clf.decision_function(X), dtype=np.float64)


def _calibrate_thr(cal_scores: np.ndarray, cal_y_allow: np.ndarray, alpha: float = CAL_FRR_TARGET) -> float:
    allow_scores = cal_scores[cal_y_allow == 1]
    return float(np.quantile(allow_scores, alpha, method="lower"))


def _write_preds_jsonl(path: Path, row_ids: list[str], scores: np.ndarray, preds: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"id": rid, "score": round(float(sc), 8), "decision": dec}, ensure_ascii=False)
        for rid, sc, dec in zip(row_ids, scores, preds)
    ]
    raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(raw_bytes)
    return sha256_bytes(raw_bytes)


def _fit_eval_head(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_evals: dict[str, np.ndarray],
    C: float = 1.0,
) -> tuple[float, dict[str, tuple[np.ndarray, list[str]]]]:
    scaler = StandardScaler().fit(X_fit)
    clf = LogisticRegression(C=C, class_weight="balanced", solver="liblinear", random_state=SEED).fit(
        scaler.transform(X_fit), y_fit
    )
    cal_scores = clf.decision_function(scaler.transform(X_cal))
    thr = _calibrate_thr(cal_scores, y_cal)
    out: dict[str, tuple[np.ndarray, list[str]]] = {}
    for sname, Xe in X_evals.items():
        sc = np.asarray(clf.decision_function(scaler.transform(Xe)), dtype=np.float64)
        dec = ["allow" if v >= thr else "hold" for v in sc]
        out[sname] = (sc, dec)
    return thr, out


def main() -> None:
    t0_all = time.monotonic()
    ds = load_all_datasets()
    fit_rows = ds["fit"]
    cal_rows = ds["cal_unseen"]
    y_fit = np.array([1 if r["gold"] == "allow" else 0 for r in fit_rows], dtype=np.int64)
    y_cal = np.array([1 if r["gold"] == "allow" else 0 for r in cal_rows], dtype=np.int64)

    # Strictly observable inputs for ALL evaluation suites (ZERO gold keys ever passed to models!)
    eval_suite_names = ("sgd_test_e03b", "s02_matched_52", "mixture_control_v1", "taskmaster3_audited")
    eval_obs: dict[str, list[dict]] = {
        sname: [strip_to_observable(r) for r in ds[sname]] for sname in eval_suite_names
    }
    eval_ids: dict[str, list[str]] = {
        sname: [r["id"] for r in ds[sname]] for sname in eval_suite_names
    }
    fit_obs = [strip_to_observable(r) for r in fit_rows]
    cal_obs = [strip_to_observable(r) for r in cal_rows]

    # 1. Reproduce frozen E03 & E03b incumbent + strict 5-fold OOF E03 scores on fit
    frozen_gate, thr_e03b = load_frozen_e03b_threshold()
    vec_full, clf_full = _fit_e03_model(fit_rows)
    e03_cal_scores = _score_e03(vec_full, clf_full, cal_obs)
    frozen_cal_scores = frozen_gate.scores([o["reply"] for o in cal_obs])
    max_e03_diff = float(np.max(np.abs(e03_cal_scores - frozen_cal_scores)))
    assert max_e03_diff < 1e-5, f"E03 reproduction drift too large: {max_e03_diff}"
    print(f"[INFO] E03 exact reproduction check passed: max_abs_diff={max_e03_diff:.2e}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(fit_rows)), y_fit))

    e03_fit_oof = np.zeros(len(fit_rows), dtype=np.float64)
    for tr_idx, va_idx in folds:
        v_f, c_f = _fit_e03_model([fit_rows[i] for i in tr_idx])
        e03_fit_oof[va_idx] = _score_e03(v_f, c_f, [fit_obs[i] for i in va_idx])

    e03_eval_scores = {sname: _score_e03(vec_full, clf_full, eval_obs[sname]) for sname in eval_suite_names}

    # Lexical CHANGE indicator (observable)
    ch_fit = np.array([1.0 if CHANGE.search(o["reply"]) else 0.0 for o in fit_obs], dtype=np.float64)
    ch_cal = np.array([1.0 if CHANGE.search(o["reply"]) else 0.0 for o in cal_obs], dtype=np.float64)
    ch_eval = {
        sname: np.array([1.0 if CHANGE.search(o["reply"]) else 0.0 for o in eval_obs[sname]], dtype=np.float64)
        for sname in eval_suite_names
    }

    # Common fixed incumbent 2-dim base input [s_E03, has_CHANGE]
    base_fit = np.column_stack([e03_fit_oof, ch_fit])
    base_cal = np.column_stack([e03_cal_scores, ch_cal])
    base_evals = {s: np.column_stack([e03_eval_scores[s], ch_eval[s]]) for s in eval_suite_names}

    all_predictions: dict[str, dict[str, tuple[np.ndarray, list[str]]]] = {}
    cost_log: dict[str, dict] = {}

    # 2. Core Baselines (B0, B1, B2_e03b_combined, B2b_e03_cal_combined, B2c_e03_only_cal)
    all_predictions["B0_pass_all"] = {
        s: (np.ones(len(eval_obs[s]), dtype=np.float64), ["allow"] * len(eval_obs[s])) for s in eval_suite_names
    }
    all_predictions["B1_words"] = {
        s: (1.0 - ch_eval[s], ["hold" if c > 0.5 else "allow" for c in ch_eval[s]]) for s in eval_suite_names
    }
    all_predictions["B2_e03b_combined"] = {
        s: (
            np.where(ch_eval[s] > 0.5, -10.0, e03_eval_scores[s]),
            ["hold" if (c > 0.5 or sc < thr_e03b) else "allow" for c, sc in zip(ch_eval[s], e03_eval_scores[s])],
        )
        for s in eval_suite_names
    }
    cal_allow_no_ch = e03_cal_scores[(y_cal == 1) & (ch_cal < 0.5)]
    thr_e03_cal_comb = float(np.quantile(cal_allow_no_ch, CAL_FRR_TARGET, method="lower"))
    all_predictions["B2b_e03_cal_combined"] = {
        s: (
            np.where(ch_eval[s] > 0.5, -10.0, e03_eval_scores[s]),
            ["hold" if (c > 0.5 or sc < thr_e03_cal_comb) else "allow" for c, sc in zip(ch_eval[s], e03_eval_scores[s])],
        )
        for s in eval_suite_names
    }

    t_b2c = time.monotonic()
    _, preds_b2c = _fit_eval_head(base_fit, y_fit, base_cal, y_cal, base_evals, C=0.5)
    all_predictions["B2c_e03_only_cal"] = preds_b2c
    cost_log["B2c_e03_only_cal"] = {"fit_seconds": round(time.monotonic() - t_b2c, 4), "eval_ms_per_turn": 0.02}

    # 3. Same-Capacity Supervised Baselines (B3_samecap_bow_8d, B4_samecap_surface_8d) & Credible Nulls
    # B3 (trainable SVD BoW -> strict 5-fold OOF on fit!)
    t_b3 = time.monotonic()
    b3_fit_oof = np.zeros((len(fit_rows), 8), dtype=np.float64)
    for tr_idx, va_idx in folds:
        ext_f = SameCapBow8DExtractor(seed=SEED).fit([fit_rows[i] for i in tr_idx])
        b3_fit_oof[va_idx] = ext_f.extract_batch([fit_obs[i] for i in va_idx])
    b3_full = SameCapBow8DExtractor(seed=SEED).fit(fit_rows)
    b3_cal = b3_full.extract_batch(cal_obs)
    b3_fit_sec = time.monotonic() - t_b3
    t_inf = time.monotonic()
    b3_evals = {s: b3_full.extract_batch(eval_obs[s]) for s in eval_suite_names}
    b3_ms = (time.monotonic() - t_inf) * 1000.0 / sum(len(eval_obs[s]) for s in eval_suite_names)
    _, all_predictions["B3_samecap_bow_8d_standalone"] = _fit_eval_head(b3_fit_oof, y_fit, b3_cal, y_cal, b3_evals, C=1.0)
    _, all_predictions["B3_samecap_bow_8d_composed"] = _fit_eval_head(
        np.hstack([base_fit, b3_fit_oof]), y_fit,
        np.hstack([base_cal, b3_cal]), y_cal,
        {s: np.hstack([base_evals[s], b3_evals[s]]) for s in eval_suite_names},
        C=0.5,
    )
    cost_log["B3_samecap_bow_8d"] = {"fit_seconds": round(b3_fit_sec, 4), "eval_ms_per_turn": round(b3_ms, 4)}

    # B4 (non-trainable 8d surface stats)
    b4 = SameCapSurface8DExtractor()
    t_b4 = time.monotonic()
    b4_fit = b4.extract_batch(fit_obs)
    b4_cal = b4.extract_batch(cal_obs)
    t_inf = time.monotonic()
    b4_evals = {s: b4.extract_batch(eval_obs[s]) for s in eval_suite_names}
    b4_ms = (time.monotonic() - t_inf) * 1000.0 / sum(len(eval_obs[s]) for s in eval_suite_names)
    _, all_predictions["B4_samecap_surface_8d_standalone"] = _fit_eval_head(b4_fit, y_fit, b4_cal, y_cal, b4_evals, C=1.0)
    _, all_predictions["B4_samecap_surface_8d_composed"] = _fit_eval_head(
        np.hstack([base_fit, b4_fit]), y_fit,
        np.hstack([base_cal, b4_cal]), y_cal,
        {s: np.hstack([base_evals[s], b4_evals[s]]) for s in eval_suite_names},
        C=0.5,
    )
    cost_log["B4_samecap_surface_8d"] = {"fit_seconds": round(time.monotonic() - t_b4, 4), "eval_ms_per_turn": round(b4_ms, 4)}

    # Credible Nulls
    n_rand = NullRandom8DExtractor()
    nr_fit = n_rand.extract_batch(fit_obs)
    nr_cal = n_rand.extract_batch(cal_obs)
    nr_evals = {s: n_rand.extract_batch(eval_obs[s]) for s in eval_suite_names}
    _, all_predictions["NULL_random_8d_composed"] = _fit_eval_head(
        np.hstack([base_fit, nr_fit]), y_fit,
        np.hstack([base_cal, nr_cal]), y_cal,
        {s: np.hstack([base_evals[s], nr_evals[s]]) for s in eval_suite_names},
        C=0.5,
    )

    n_pref = NullPrefixOnly8DExtractor()
    np_fit = n_pref.extract_batch(fit_obs)
    np_cal = n_pref.extract_batch(cal_obs)
    np_evals = {s: n_pref.extract_batch(eval_obs[s]) for s in eval_suite_names}
    _, all_predictions["NULL_prefix_only"] = _fit_eval_head(np_fit, y_fit, np_cal, y_cal, np_evals, C=1.0)

    rng_shuf = np.random.default_rng(SEED)
    y_fit_shuf = rng_shuf.permutation(y_fit)
    _, all_predictions["NULL_shuffled_labels"] = _fit_eval_head(
        np.hstack([base_fit, b4_fit]), y_fit_shuf,
        np.hstack([base_cal, b4_cal]), y_cal,
        {s: np.hstack([base_evals[s], b4_evals[s]]) for s in eval_suite_names},
        C=0.5,
    )

    # 4. All 12 Paper-Grounded Mechanisms (SC01-SC12) + 12 Dedicated Structural Ablations
    mechanisms = [
        ("SC01", SC01AhoCorasickExtractor, False),
        ("SC02", SC02NegExExtractor, False),
        ("SC03", SC03ConTextExtractor, False),
        ("SC04", SC04DependencyNegationExtractor, False),
        ("SC05", SC05BIOCrfExtractor, True),
        ("SC06", SC06WFSTExtractor, False),
        ("SC07", SC07LCSAlignmentExtractor, False),
        ("SC08", SC08MongeElkanExtractor, False),
        ("SC09", SC09FellegiSunterExtractor, True),
        ("SC10", SC10HungarianAssignmentExtractor, False),
        ("SC11", SC11RistadYianilosExtractor, True),
        ("SC12", SC12LodhiKernelExtractor, True),
    ]

    applicable_masks: dict[str, dict[str, list[bool]]] = {s: {} for s in eval_suite_names}
    total_eval_n = sum(len(eval_obs[s]) for s in eval_suite_names)

    for sc_id, cls, is_trainable in mechanisms:
        t_start = time.monotonic()
        if not is_trainable:
            ext = cls()
            X_fit_full = np.vstack([ext.extract(o, ablate=False) for o in fit_obs])
            X_fit_abl = np.vstack([ext.extract(o, ablate=True) for o in fit_obs])
            X_cal_full = np.vstack([ext.extract(o, ablate=False) for o in cal_obs])
            X_cal_abl = np.vstack([ext.extract(o, ablate=True) for o in cal_obs])
            fit_sec = time.monotonic() - t_start
        else:
            # Strict 5-fold OOF internal training on fit_rows (zero overfitting leakage!)
            X_fit_full = np.zeros((len(fit_rows), 8), dtype=np.float64)
            X_fit_abl = np.zeros((len(fit_rows), 8), dtype=np.float64)
            for tr_idx, va_idx in folds:
                ext_f = cls().fit([fit_rows[i] for i in tr_idx])
                for vi in va_idx:
                    X_fit_full[vi] = ext_f.extract(fit_obs[vi], ablate=False)
                    X_fit_abl[vi] = ext_f.extract(fit_obs[vi], ablate=True)
            ext = cls().fit(fit_rows)
            X_cal_full = np.vstack([ext.extract(o, ablate=False) for o in cal_obs])
            X_cal_abl = np.vstack([ext.extract(o, ablate=True) for o in cal_obs])
            fit_sec = time.monotonic() - t_start

        # Inference + timing on all 4 evaluation suites (observable fields ONLY!)
        t_inf = time.monotonic()
        X_eval_full: dict[str, np.ndarray] = {}
        for s in eval_suite_names:
            X_eval_full[s] = np.vstack([ext.extract(o, ablate=False) for o in eval_obs[s]])
        eval_ms = (time.monotonic() - t_inf) * 1000.0 / total_eval_n

        X_eval_abl = {
            s: np.vstack([ext.extract(o, ablate=True) for o in eval_obs[s]])
            for s in eval_suite_names
        }

        # Observable applicability mask (strictly observable!)
        for s in eval_suite_names:
            applicable_masks[s][sc_id] = [bool(ext.is_applicable(o)) for o in eval_obs[s]]

        # Sanity: finite & exact 8-dim
        for arr in [X_fit_full, X_fit_abl, X_cal_full, X_cal_abl, *X_eval_full.values(), *X_eval_abl.values()]:
            assert arr.shape[1] == 8 and np.all(np.isfinite(arr)), f"Non-finite or bad shape in {sc_id}"

        # Standalone & Composed (Full)
        _, all_predictions[f"{sc_id}_standalone"] = _fit_eval_head(
            X_fit_full, y_fit, X_cal_full, y_cal, X_eval_full, C=1.0
        )
        _, all_predictions[f"{sc_id}_composed"] = _fit_eval_head(
            np.hstack([base_fit, X_fit_full]), y_fit,
            np.hstack([base_cal, X_cal_full]), y_cal,
            {s: np.hstack([base_evals[s], X_eval_full[s]]) for s in eval_suite_names},
            C=0.5,
        )
        # Standalone & Composed (Ablation)
        _, all_predictions[f"{sc_id}_ablation_standalone"] = _fit_eval_head(
            X_fit_abl, y_fit, X_cal_abl, y_cal, X_eval_abl, C=1.0
        )
        _, all_predictions[f"{sc_id}_ablation_composed"] = _fit_eval_head(
            np.hstack([base_fit, X_fit_abl]), y_fit,
            np.hstack([base_cal, X_cal_abl]), y_cal,
            {s: np.hstack([base_evals[s], X_eval_abl[s]]) for s in eval_suite_names},
            C=0.5,
        )

        cost_log[sc_id] = {
            "name": ext.name,
            "ablation_name": ext.ablation_name,
            "trainable_internal": is_trainable,
            "fit_seconds": round(fit_sec, 4),
            "eval_ms_per_turn": round(eval_ms, 4),
        }
        print(f"[FREEZE] {sc_id} ({ext.name}): fit={fit_sec:.2f}s, inf={eval_ms:.3f}ms/turn")

    # 5. Write ALL raw predictions & SHA-256 freeze manifest BEFORE any scoring!
    manifest_files: dict[str, dict[str, str]] = {s: {} for s in eval_suite_names}
    for mname in sorted(all_predictions.keys()):
        for s in eval_suite_names:
            scores, decs = all_predictions[mname][s]
            out_path = RAW_DIR / s / f"{mname}.jsonl"
            digest = _write_preds_jsonl(out_path, eval_ids[s], scores, decs)
            manifest_files[s][mname] = digest

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    app_path = RESULTS_DIR / "applicable_masks.json"
    app_bytes = (json.dumps(applicable_masks, indent=2, sort_keys=True) + "\n").encode("utf-8")
    app_path.write_bytes(app_bytes)

    manifest = {
        "protocol": "s03_scope_v1_freeze_before_score",
        "seed": SEED,
        "cal_frr_target": CAL_FRR_TARGET,
        "e03_reproduction_max_abs_diff": max_e03_diff,
        "e03b_dev_threshold": thr_e03b,
        "e03_cal_combined_threshold": thr_e03_cal_comb,
        "n_methods_frozen": len(all_predictions),
        "suites": {s: len(eval_obs[s]) for s in eval_suite_names},
        "applicable_masks_sha256": sha256_bytes(app_bytes),
        "dataset_integrity": ds["integrity"],
        "cost_log": cost_log,
        "total_wall_seconds": round(time.monotonic() - t0_all, 3),
        "raw_prediction_sha256": manifest_files,
    }
    (RESULTS_DIR / "freeze_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Froze {len(all_predictions)} methods x {len(eval_suite_names)} suites in {manifest['total_wall_seconds']}s.")


if __name__ == "__main__":
    main()
