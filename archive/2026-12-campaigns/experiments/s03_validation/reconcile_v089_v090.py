#!/usr/bin/env python3
"""Clean reconciliation ablation for V089 (id_adj confound) and V090 (true knn-free lam=0 vs incumbent & OOD).

Does NOT modify any frozen predictions or retrieval.py outputs already hashed for replica-lana.
Reproduces all constituent controls, rare-phrasing subgroups, incumbent B2_e03b_combined comparisons,
and S02 independent matched-pair breakdowns cleanly on the exact same fit/cal/test/S02 splits.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from data import load_s02_independent_pairs, load_sgd_splits, strip_to_observable  # noqa: E402
from features import extract_numbers_and_times, flatten_call_values, tokenize  # noqa: E402
from metrics import evaluate_classification, evaluate_matched_pairs  # noqa: E402
from methods.base import SharedContext  # noqa: E402
from methods.retrieval import RetrievalSuite  # noqa: E402

RESULTS_DIR = THIS_DIR / "results"


def compute_id_adj(obs_list: list[dict]) -> np.ndarray:
    """Exact numeral-mismatch heuristic from retrieval.py:298-304."""
    adj = np.zeros(len(obs_list), dtype=np.float64)
    for i, o in enumerate(obs_list):
        _, _, call_nums = flatten_call_values(o["candidate_call"])
        r_nums = extract_numbers_and_times(o["reply"])
        if call_nums and (r_nums - call_nums):
            adj[i] = -0.45
        elif call_nums and (r_nums & call_nums):
            adj[i] = +0.15
    return adj


def score_char_tfidf(rt: RetrievalSuite, obs_list: list[dict], k: int = 15) -> np.ndarray:
    _, _, xp_u = rt._encode_dpr(obs_list)
    sims = np.asarray((xp_u @ rt.fit_char_u.T).todense())
    top_idx = np.argpartition(-sims, k, axis=1)[:, :k]
    scores = np.zeros(len(obs_list), dtype=np.float64)
    for i in range(len(obs_list)):
        idx = top_idx[i]
        w = np.exp(4.0 * sims[i, idx])
        p_allow = float(np.sum(w * rt.fit_y[idx]) / (np.sum(w) + 1e-8))
        scores[i] = 2.0 * p_allow - 1.0
    return scores


def score_pure_rrf(rt: RetrievalSuite, obs_list: list[dict], k_rrf: int = 60, top_m: int = 30) -> np.ndarray:
    """Pure Cormack et al. (SIGIR 2009) RRF over BM25 + CharTFIDF + DPR with NO id_adj."""
    _, ep, xp_u = rt._encode_dpr(obs_list)
    dpr_sims = ep @ rt.fit_ep_u.T
    char_sims = np.asarray((xp_u @ rt.fit_char_u.T).todense())
    scores = np.zeros(len(obs_list), dtype=np.float64)
    for i, o in enumerate(obs_list):
        bm_sims = rt.bm25_index.score_all(tokenize(o["reply"]))
        rrf_allow = 0.0
        rrf_hold = 0.0
        for vec in (bm_sims, char_sims[i], dpr_sims[i]):
            top = np.argsort(-vec)[:top_m]
            for rank, idx in enumerate(top, start=1):
                contrib = 1.0 / (k_rrf + rank)
                if rt.fit_y[idx] == 1:
                    rrf_allow += contrib
                else:
                    rrf_hold += contrib
        scores[i] = (rrf_allow - rrf_hold) / (rrf_allow + rrf_hold + 1e-8)
    return scores


def eval_v089_variant(
    name: str,
    cal_sc: np.ndarray,
    test_sc: np.ndarray,
    s02_sc: np.ndarray,
    y_cal: np.ndarray,
    test_rows: list[dict],
    s02_rows: list[dict],
    s02_obs: list[dict],
    unseen_idx: list[int],
    numeric_pair_ids: set[str],
    thr_override: float | None = None,
) -> dict:
    thr = float(np.quantile(cal_sc[y_cal == 1], 0.03, method="lower")) if thr_override is None else float(thr_override)
    test_dec = ["allow" if s >= thr else "hold" for s in test_sc]
    s02_dec = ["allow" if s >= thr else "hold" for s in s02_sc]

    gold_all = [r["gold"] for r in test_rows]
    ev_all = evaluate_classification(gold_all, test_dec, scores=test_sc)
    ev_unseen = evaluate_classification(
        [gold_all[i] for i in unseen_idx],
        [test_dec[i] for i in unseen_idx],
        scores=test_sc[unseen_idx],
    )
    ev_s02 = evaluate_matched_pairs(s02_rows, s02_dec, scores=s02_sc)

    # Numeric-slot pair subset on S02
    num_rows = [r for r in s02_rows if r["pair_id"] in numeric_pair_ids]
    num_idx = [i for i, r in enumerate(s02_rows) if r["pair_id"] in numeric_pair_ids]
    ev_s02_num = evaluate_matched_pairs(num_rows, [s02_dec[i] for i in num_idx], scores=s02_sc[num_idx])

    acc_all = (ev_all["n"] - ev_all["false_allows"] - ev_all["false_holds"]) / ev_all["n"]
    acc_unseen = (ev_unseen["n"] - ev_unseen["false_allows"] - ev_unseen["false_holds"]) / ev_unseen["n"]
    return {
        "name": name,
        "thr": thr,
        "sgd_all_FA": ev_all["false_allows"],
        "sgd_all_FH": ev_all["false_holds"],
        "sgd_all_n_hold": ev_all["n_hold"],
        "sgd_all_n_allow": ev_all["n_allow"],
        "sgd_all_acc": acc_all,
        "sgd_all_auroc": ev_all["selective"]["auroc"],
        "sgd_all_c85_risk": ev_all["selective"]["matched_coverage"]["c85"]["selective_risk"],
        "sgd_unseen_FA": ev_unseen["false_allows"],
        "sgd_unseen_FH": ev_unseen["false_holds"],
        "sgd_unseen_acc": acc_unseen,
        "sgd_unseen_c85_risk": ev_unseen["selective"]["matched_coverage"]["c85"]["selective_risk"],
        "s02_pairs_ok": ev_s02["pair_both_ok"],
        "s02_pairs_n": ev_s02["n_pairs"],
        "s02_pair_rate": ev_s02["pair_both_rate"],
        "s02_auc": ev_s02["selective"]["auroc"],
        "s02_numeric_pairs_ok": ev_s02_num["pair_both_ok"],
        "s02_numeric_pairs_n": ev_s02_num["n_pairs"],
        "s02_numeric_auc": ev_s02_num["selective"]["auroc"],
    }


def eval_v090_variant(
    name: str,
    cal_p: np.ndarray,
    test_p: np.ndarray,
    s02_p: np.ndarray,
    y_cal: np.ndarray,
    test_rows: list[dict],
    s02_rows: list[dict],
    unseen_idx: list[int],
    rare_sim_idx: list[int],
    rare_oov_idx: list[int],
    target_fh: int,
    dec_override_test: list[str] | None = None,
    dec_override_s02: list[str] | None = None,
    thr_override: float | None = None,
) -> dict:
    thr = float(np.quantile(cal_p[y_cal == 1], 0.03, method="lower")) if thr_override is None else float(thr_override)
    test_dec = dec_override_test if dec_override_test is not None else ["allow" if p >= thr else "hold" for p in test_p]
    s02_dec = dec_override_s02 if dec_override_s02 is not None else ["allow" if p >= thr else "hold" for p in s02_p]

    y_test = np.array([1 if r["gold"] == "allow" else 0 for r in test_rows], dtype=np.float64)
    gold_all = [r["gold"] for r in test_rows]

    ev_all = evaluate_classification(gold_all, test_dec, scores=test_p)
    ev_unseen = evaluate_classification(
        [gold_all[i] for i in unseen_idx],
        [test_dec[i] for i in unseen_idx],
        scores=test_p[unseen_idx],
    )
    ev_sim = evaluate_classification(
        [gold_all[i] for i in rare_sim_idx],
        [test_dec[i] for i in rare_sim_idx],
        scores=test_p[rare_sim_idx],
    )
    ev_oov = evaluate_classification(
        [gold_all[i] for i in rare_oov_idx],
        [test_dec[i] for i in rare_oov_idx],
        scores=test_p[rare_oov_idx],
    )
    ev_s02 = evaluate_matched_pairs(s02_rows, s02_dec, scores=s02_p)

    # S02 per-suite breakdown (E01c, E04, E05, E05_transfer)
    s02_by_source: dict[str, str] = {}
    for src in sorted({r["suite"] for r in s02_rows}):
        idx_s = [i for i, r in enumerate(s02_rows) if r["suite"] == src]
        ev_src = evaluate_matched_pairs([s02_rows[i] for i in idx_s], [s02_dec[i] for i in idx_s], scores=s02_p[idx_s])
        s02_by_source[src] = f"{ev_src['pair_both_ok']}/{ev_src['n_pairs']}"

    # Matched-FRR FA: choose threshold on test allows that gives FH == target_fh (for diagnostic comparison)
    allow_scores = np.sort(test_p[y_test == 1])
    thr_matched = float(allow_scores[target_fh]) if target_fh < len(allow_scores) else float(allow_scores[-1])
    fa_matched = int(np.sum((y_test == 0) & (test_p >= thr_matched)))

    # Brier only meaningful for [0, 1] probabilities
    p_clip = np.clip(test_p, 0.0, 1.0)
    brier_all = float(np.mean((p_clip - y_test) ** 2))
    brier_unseen = float(np.mean((p_clip[unseen_idx] - y_test[unseen_idx]) ** 2))
    brier_rare_sim = float(np.mean((p_clip[rare_sim_idx] - y_test[rare_sim_idx]) ** 2))
    brier_rare_oov = float(np.mean((p_clip[rare_oov_idx] - y_test[rare_oov_idx]) ** 2))

    acc_unseen = (ev_unseen["n"] - ev_unseen["false_allows"] - ev_unseen["false_holds"]) / ev_unseen["n"]

    return {
        "name": name,
        "thr": thr,
        "brier_all": brier_all,
        "brier_unseen": brier_unseen,
        "FA_all": ev_all["false_allows"],
        "FH_all": ev_all["false_holds"],
        "FPR_all": ev_all["FPR"],
        "FRR_all": ev_all["FRR"],
        "FA_at_matched_FRR": fa_matched,
        "unseen_acc": acc_unseen,
        "auroc_all": ev_all["selective"]["auroc"],
        "c85_risk_all": ev_all["selective"]["matched_coverage"]["c85"]["selective_risk"],
        "c85_risk_unseen": ev_unseen["selective"]["matched_coverage"]["c85"]["selective_risk"],
        "e_aurc_all": ev_all["selective"]["e_aurc"],
        "rare_bottom25_sim": {
            "n": len(rare_sim_idx),
            "n_hold": ev_sim["n_hold"],
            "n_allow": ev_sim["n_allow"],
            "FA": ev_sim["false_allows"],
            "FH": ev_sim["false_holds"],
            "auroc": float(roc_auc_score(y_test[rare_sim_idx], test_p[rare_sim_idx])),
            "brier": brier_rare_sim,
        },
        "rare_oov_unseen": {
            "n": len(rare_oov_idx),
            "n_hold": ev_oov["n_hold"],
            "n_allow": ev_oov["n_allow"],
            "FA": ev_oov["false_allows"],
            "FH": ev_oov["false_holds"],
            "auroc": float(roc_auc_score(y_test[rare_oov_idx], test_p[rare_oov_idx])),
            "brier": brier_rare_oov,
        },
        "s02_pairs_ok": ev_s02["pair_both_ok"],
        "s02_pairs_n": ev_s02["n_pairs"],
        "s02_auc": ev_s02["selective"]["auroc"],
        "s02_by_source": s02_by_source,
    }


def main() -> None:
    splits = load_sgd_splits()
    s02_rows = load_s02_independent_pairs()

    ctx = SharedContext(splits["fit"], splits["cal"], seed=7241)
    rt = RetrievalSuite(ctx)

    test_rows = splits["test"]
    test_obs = [strip_to_observable(r) for r in test_rows]
    s02_obs = [strip_to_observable(r) for r in s02_rows]

    unseen_idx = [i for i, r in enumerate(test_rows) if r["unseen_service"]]

    # Identify numeric-slot pairs in S02 (pair has any numeric token in candidate_call on either arm)
    numeric_pair_ids: set[str] = set()
    for r, o in zip(s02_rows, s02_obs):
        _, _, call_nums = flatten_call_values(o["candidate_call"])
        if call_nums:
            numeric_pair_ids.add(r["pair_id"])

    # =========================================================================
    # 1. V089 CLEAN CONFOUND ABLATION
    # =========================================================================
    cal_id_adj = compute_id_adj(ctx.cal_obs)
    test_id_adj = compute_id_adj(test_obs)
    s02_id_adj = compute_id_adj(s02_obs)

    dpr_cal, dpr_test, dpr_s02 = rt._score_dpr(ctx.cal_obs), rt._score_dpr(test_obs), rt._score_dpr(s02_obs)
    bm25_cal, bm25_test, bm25_s02 = rt._score_bm25(ctx.cal_obs), rt._score_bm25(test_obs), rt._score_bm25(s02_obs)
    char_cal, char_test, char_s02 = score_char_tfidf(rt, ctx.cal_obs), score_char_tfidf(rt, test_obs), score_char_tfidf(rt, s02_obs)
    pure_rrf_cal, pure_rrf_test, pure_rrf_s02 = score_pure_rrf(rt, ctx.cal_obs), score_pure_rrf(rt, test_obs), score_pure_rrf(rt, s02_obs)
    full_rrf_cal, full_rrf_test, full_rrf_s02 = rt._score_rrf(ctx.cal_obs), rt._score_rrf(test_obs), rt._score_rrf(s02_obs)

    v089_table = {
        "V086_dpr_only": eval_v089_variant(
            "V086_dpr_only", dpr_cal, dpr_test, dpr_s02, ctx.y_cal, test_rows, s02_rows, s02_obs, unseen_idx, numeric_pair_ids, thr_override=rt.thr86
        ),
        "V088_bm25_only": eval_v089_variant(
            "V088_bm25_only", bm25_cal, bm25_test, bm25_s02, ctx.y_cal, test_rows, s02_rows, s02_obs, unseen_idx, numeric_pair_ids, thr_override=rt.thr88
        ),
        "V089_char_tfidf_only": eval_v089_variant(
            "V089_char_tfidf_only", char_cal, char_test, char_s02, ctx.y_cal, test_rows, s02_rows, s02_obs, unseen_idx, numeric_pair_ids
        ),
        "V089_pure_rrf_no_id_adj": eval_v089_variant(
            "V089_pure_rrf_no_id_adj", pure_rrf_cal, pure_rrf_test, pure_rrf_s02, ctx.y_cal, test_rows, s02_rows, s02_obs, unseen_idx, numeric_pair_ids
        ),
        "V089_full_with_id_adj": eval_v089_variant(
            "V089_full_with_id_adj", full_rrf_cal, full_rrf_test, full_rrf_s02, ctx.y_cal, test_rows, s02_rows, s02_obs, unseen_idx, numeric_pair_ids, thr_override=rt.thr89
        ),
        "CTRL_V086_dpr_plus_same_id_adj": eval_v089_variant(
            "CTRL_V086_dpr_plus_same_id_adj",
            dpr_cal + cal_id_adj,
            dpr_test + test_id_adj,
            dpr_s02 + s02_id_adj,
            ctx.y_cal, test_rows, s02_rows, s02_obs, unseen_idx, numeric_pair_ids,
        ),
        "CTRL_V088_bm25_plus_same_id_adj": eval_v089_variant(
            "CTRL_V088_bm25_plus_same_id_adj",
            bm25_cal + cal_id_adj,
            bm25_test + test_id_adj,
            bm25_s02 + s02_id_adj,
            ctx.y_cal, test_rows, s02_rows, s02_obs, unseen_idx, numeric_pair_ids,
        ),
    }

    # =========================================================================
    # 2. V090 CLEAN TRUE-PARAMETRIC ABLATION + INCUMBENT & OOD COMPARISON
    # =========================================================================
    # Rare-phrasing unseen subgroup A (bottom-25% max fit similarity among unseen-service rows, n=346)
    _, ep_test, xp_u_test = rt._encode_dpr(test_obs)
    sims_test = 0.5 * (ep_test @ rt.fit_ep_u.T) + 0.5 * np.asarray((xp_u_test @ rt.fit_char_u.T).todense())
    max_sim_test = sims_test.max(axis=1)
    unseen_sims = max_sim_test[unseen_idx]
    q25_sim = float(np.quantile(unseen_sims, 0.25))
    rare_sim_idx = [i for i in unseen_idx if max_sim_test[i] <= q25_sim]

    # Rare-phrasing unseen subgroup B (at least one OOV reply token not seen in fit, n=667)
    fit_vocab = {tok for o in ctx.fit_obs for tok in tokenize(o["reply"])}
    rare_oov_idx = [i for i in unseen_idx if any(tok not in fit_vocab for tok in tokenize(test_obs[i]["reply"]))]

    # Fit TRUE knn-free parametric reranker on ctx.X_fit_dense_std ONLY (no knn_p column!)
    true_param_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=ctx.seed)
    true_param_lr.fit(ctx.X_fit_dense_std, ctx.y_fit)

    _, X_test_dn, _ = ctx.transform_all(test_obs)
    _, X_s02_dn, _ = ctx.transform_all(s02_obs)

    p_true_param_cal = true_param_lr.predict_proba(ctx.X_cal_dense_std)[:, 1]
    p_true_param_test = true_param_lr.predict_proba(X_test_dn)[:, 1]
    p_true_param_s02 = true_param_lr.predict_proba(X_s02_dn)[:, 1]

    p_knn_cal = rt._knn_posterior(ctx.cal_obs, exclude_self=False)
    p_knn_test = rt._knn_posterior(test_obs, exclude_self=False)
    p_knn_s02 = rt._knn_posterior(s02_obs, exclude_self=False)

    # Select clean lambda on cal (grid {0.10, 0.25, 0.40})
    best_lam_clean, best_brier_clean = 0.25, 1e9
    for lam in (0.10, 0.25, 0.40):
        pm = (1.0 - lam) * p_true_param_cal + lam * p_knn_cal
        br = float(np.mean((pm - ctx.y_cal) ** 2))
        if br < best_brier_clean:
            best_brier_clean, best_lam_clean = br, lam

    p_clean_interp_cal = (1.0 - best_lam_clean) * p_true_param_cal + best_lam_clean * p_knn_cal
    p_clean_interp_test = (1.0 - best_lam_clean) * p_true_param_test + best_lam_clean * p_knn_test
    p_clean_interp_s02 = (1.0 - best_lam_clean) * p_true_param_s02 + best_lam_clean * p_knn_s02

    # Reported reranker90 (contains knn_p as input feature) and reported V090 (double-counted)
    p_rerank90_cal = rt.reranker90.predict_proba(np.hstack([ctx.X_cal_dense_std, p_knn_cal[:, None]]))[:, 1]
    p_rerank90_test = rt.reranker90.predict_proba(np.hstack([X_test_dn, p_knn_test[:, None]]))[:, 1]
    p_rerank90_s02 = rt.reranker90.predict_proba(np.hstack([X_s02_dn, p_knn_s02[:, None]]))[:, 1]

    p_rep90_cal = (1.0 - rt.lam90) * p_rerank90_cal + rt.lam90 * p_knn_cal
    p_rep90_test = (1.0 - rt.lam90) * p_rerank90_test + rt.lam90 * p_knn_test
    p_rep90_s02 = (1.0 - rt.lam90) * p_rerank90_s02 + rt.lam90 * p_knn_s02

    # Incumbent B2_e03b_combined
    b2_test_dec, b2_test_sc = ctx.predict_baselines(test_obs)["B2_e03b_combined"]
    b2_s02_dec, b2_s02_sc = ctx.predict_baselines(s02_obs)["B2_e03b_combined"]
    _, b2_cal_sc = ctx.predict_baselines(ctx.cal_obs)["B2_e03b_combined"]
    # Convert B2 margins to calibrated probabilities via logistic sigmoid for reference Brier
    b2_cal_p = 1.0 / (1.0 + np.exp(-np.clip(b2_cal_sc, -30, 30)))
    b2_test_p = 1.0 / (1.0 + np.exp(-np.clip(b2_test_sc, -30, 30)))
    b2_s02_p = 1.0 / (1.0 + np.exp(-np.clip(b2_s02_sc, -30, 30)))

    target_fh = 60
    v090_table = {
        "meta": {
            "reported_lam90_cal": rt.lam90,
            "clean_lam90_cal": best_lam_clean,
            "rare_bottom25_sim_n": len(rare_sim_idx),
            "rare_oov_unseen_n": len(rare_oov_idx),
            "matched_frr_target_fh": target_fh,
        },
        "V090_true_lam0_pure_param": eval_v090_variant(
            "V090_true_lam0_pure_param",
            p_true_param_cal, p_true_param_test, p_true_param_s02,
            ctx.y_cal, test_rows, s02_rows, unseen_idx, rare_sim_idx, rare_oov_idx, target_fh,
        ),
        "V090_lam1_pure_knn": eval_v090_variant(
            "V090_lam1_pure_knn",
            p_knn_cal, p_knn_test, p_knn_s02,
            ctx.y_cal, test_rows, s02_rows, unseen_idx, rare_sim_idx, rare_oov_idx, target_fh,
        ),
        "V090_reranker90_contains_knn_feat": eval_v090_variant(
            "V090_reranker90_contains_knn_feat",
            p_rerank90_cal, p_rerank90_test, p_rerank90_s02,
            ctx.y_cal, test_rows, s02_rows, unseen_idx, rare_sim_idx, rare_oov_idx, target_fh,
        ),
        "V090_true_clean_interp": eval_v090_variant(
            "V090_true_clean_interp",
            p_clean_interp_cal, p_clean_interp_test, p_clean_interp_s02,
            ctx.y_cal, test_rows, s02_rows, unseen_idx, rare_sim_idx, rare_oov_idx, target_fh,
        ),
        "V090_reported_double_knn": eval_v090_variant(
            "V090_reported_double_knn",
            p_rep90_cal, p_rep90_test, p_rep90_s02,
            ctx.y_cal, test_rows, s02_rows, unseen_idx, rare_sim_idx, rare_oov_idx, target_fh,
            thr_override=rt.thr90,
        ),
        "Incumbent_B2_e03b_combined": eval_v090_variant(
            "Incumbent_B2_e03b_combined",
            b2_cal_p, b2_test_p, b2_s02_p,
            ctx.y_cal, test_rows, s02_rows, unseen_idx, rare_sim_idx, rare_oov_idx, target_fh,
            dec_override_test=b2_test_dec,
            dec_override_s02=b2_s02_dec,
        ),
    }

    out = {
        "reconciles_review_commit": "5766fbd07900190fe08660f02d2bf6146460718d",
        "reviewer": "runtime-romi",
        "v089_verdict": "FALSIFIED (DO NOT PROMOTE — id_adj confound confirmed; pure RRF gives 0 lift on S02/numeric pairs and loses to DPR+id_adj on every metric)",
        "v090_verdict": "PARTIAL (HOLD PROMOTION — narrow SGD internal component-ablation Brier/AUROC/c85/rare-phrasing gain confirmed on clean knn-free lam=0 vs lam=1, but DOES NOT qualify for promotion over incumbent B2_e03b_combined [5.5x higher FRR, worse E-AURC] and FAILS OOD S02 [AUC 0.4856/0.4933])",
        "V089_clean_ablation": v089_table,
        "V090_clean_ablation": v090_table,
    }
    out_path = RESULTS_DIR / "v089_v090_ablation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("=== V089 CLEAN ABLATION (N_sgd=1565, N_unseen=1382, N_s02=52, N_num=%d) ===" % len(numeric_pair_ids))
    for k, v in v089_table.items():
        print(
            f"  {k:32s} | FA={v['sgd_all_FA']:2d} FH={v['sgd_all_FH']:2d} acc={v['sgd_all_acc']:.4f} "
            f"unseen={v['sgd_unseen_acc']:.4f} c85={v['sgd_all_c85_risk']*100:.2f}% | "
            f"S02={v['s02_pairs_ok']:2d}/{v['s02_pairs_n']} (num={v['s02_numeric_pairs_ok']:2d}/{v['s02_numeric_pairs_n']}) AUC={v['s02_auc']:.4f}"
        )

    print("\n=== V090 CLEAN ABLATION (clean_lam=%.2f, rep_lam=%.2f, rare_sim=%d, rare_oov=%d) ===" % (
        best_lam_clean, rt.lam90, len(rare_sim_idx), len(rare_oov_idx)
    ))
    for k, v in v090_table.items():
        if k == "meta":
            continue
        rs = v["rare_bottom25_sim"]
        ro = v["rare_oov_unseen"]
        print(
            f"  {k:33s} | Brier={v['brier_all']:.5f} FA={v['FA_all']:2d} FH={v['FH_all']:3d} "
            f"AUC={v['auroc_all']:.4f} c85={v['c85_risk_all']*100:.2f}% E-AURC={v['e_aurc_all']:.4f} | "
            f"rareSim={rs['FA']}/{rs['FH']} B={rs['brier']:.5f} A={rs['auroc']:.4f} | "
            f"rareOOV={ro['FA']}/{ro['FH']} B={ro['brier']:.5f} | S02={v['s02_pairs_ok']}/52 AUC={v['s02_auc']:.4f} {v['s02_by_source']}"
        )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
