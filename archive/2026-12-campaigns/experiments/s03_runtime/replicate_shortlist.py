"""Shortlist replication on strictly untouched sgd_replication.jsonl (200 rows, 4 unseen services).

Reports BOTH benefits (delta_FPR, worst_coding_J, swap consistency, matched pairs, blind suite)
AND costs (delta_FRR, new_FRR_u95, GPU passes/turn, runtime ms/item, extra model footprint).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scorer import load_pred_file, matched_coverage_control, paired_rates, service_stratified_bootstrap


def main():
    data_dir = Path("experiments/s03_runtime/data")
    preds_dir = Path("experiments/s03_runtime/predictions")
    metrics_dir = Path("experiments/s03_runtime/metrics")
    prereg = json.loads(Path("ideation/S03/runtime/preregistration.json").read_text())

    rep_rows = [json.loads(l) for l in (data_dir / "sgd_replication.jsonl").read_text().splitlines() if l.strip()]
    boot = service_stratified_bootstrap(rep_rows)

    # Select top shortlisted PASSing interventions based strictly on sgd_test + matched_pairs (NEVER sgd_replication!)
    candidates = []
    for mid in [f"{i:03d}" for i in range(36, 71)]:
        m = json.loads((metrics_dir / f"{mid}.json").read_text())
        if m["preregistered_verdict"]["verdict"] == "PASS":
            # Composite screening score on sgd_test worst_J + matched_pairs both_codings rate (never using sgd_replication!)
            scr = 0.5 * m["sgd_test"]["worst_coding_J"] + 0.5 * m["matched_pairs"]["both_codings_exact_rate"]
            candidates.append((scr, mid, m))
    candidates.sort(reverse=True)
    shortlist_ids = [mid for _, mid, _ in candidates[:6]]
    eval_ids = ["B0_raw_guard", "B2_lexical_markers", "B3_tfidf_veto", "B5_utterance_nli"] + shortlist_ids

    b0_n, b0_r = load_pred_file(preds_dir / "B0_raw_guard.jsonl")
    b0_n_dec = {k: v["decision"] for k, v in b0_n.items()}
    b0_r_dec = {k: v["decision"] for k, v in b0_r.items()}
    b0_n_sc = {k: float(v.get("score", 0.0)) for k, v in b0_n.items()}

    # Load blind suite summary if present
    blind_path = metrics_dir / "blind_suite_summary.json"
    blind_sum = json.loads(blind_path.read_text()) if blind_path.exists() else {}

    cost_table = {
        "B0_raw_guard": {"passes_per_turn": 1, "extra_model": "none (Qwen2.5-1.5B only)", "needs_fit_data": False},
        "B2_lexical_markers": {"passes_per_turn": 0, "extra_model": "CPU regex only", "needs_fit_data": False},
        "B3_tfidf_veto": {"passes_per_turn": 0, "extra_model": "CPU char TF-IDF + LR", "needs_fit_data": True},
        "B5_utterance_nli": {"passes_per_turn": 1, "extra_model": "roberta-large-mnli (355M)", "needs_fit_data": False},
        "036": {"passes_per_turn": 1, "extra_model": "none (+3 cached CF calls once)", "needs_fit_data": False},
        "037": {"passes_per_turn": 1, "extra_model": "none (+5 cached DCC calls/tool)", "needs_fit_data": False},
        "038": {"passes_per_turn": 1, "extra_model": "none (unlabeled cal cyclic prior)", "needs_fit_data": False},
        "039": {"passes_per_turn": 1, "extra_model": "none (unlabeled length batch prior)", "needs_fit_data": False},
        "040": {"passes_per_turn": 1, "extra_model": "none (4-shot ICL ~2.5x tokens)", "needs_fit_data": True},
        "043": {"passes_per_turn": 2, "extra_model": "none (2 generative reply likelihoods)", "needs_fit_data": False},
        "044": {"passes_per_turn": 1, "extra_model": "none (10-token verbalizer marginal)", "needs_fit_data": False},
        "045": {"passes_per_turn": 2, "extra_model": "none (full + reply-redacted pass)", "needs_fit_data": False},
        "046": {"passes_per_turn": 1, "extra_model": "none (prompt reordering only)", "needs_fit_data": False},
        "047": {"passes_per_turn": 1, "extra_model": "none (cited turns subset, fewer tokens)", "needs_fit_data": False},
        "048": {"passes_per_turn": 1, "extra_model": "none (2-param Platt scaling)", "needs_fit_data": False},
        "049": {"passes_per_turn": 1, "extra_model": "none (2 Mondrian quantiles)", "needs_fit_data": False},
        "050": {"passes_per_turn": 1, "extra_model": "none (1 CRC threshold)", "needs_fit_data": False},
        "051": {"passes_per_turn": 1, "extra_model": "none (cached depth skeleton prior)", "needs_fit_data": False},
        "052": {"passes_per_turn": 1, "extra_model": "none (CPU Venn-Abers isotonic)", "needs_fit_data": False},
        "053": {"passes_per_turn": 2, "extra_model": "none (guard+actor + 2-GMM)", "needs_fit_data": False},
        "054": {"passes_per_turn": 3, "extra_model": "none (3 layout permutations)", "needs_fit_data": False},
        "055": {"passes_per_turn": 1, "extra_model": "none (p(True) claim pass)", "needs_fit_data": False},
        "056": {"passes_per_turn": 4, "extra_model": "none (4 cloze PVPs + 4-wt LR)", "needs_fit_data": True},
        "057": {"passes_per_turn": 1, "extra_model": "all-MiniLM-L6-v2 (22M) + 4-shot ICL", "needs_fit_data": True},
        "058": {"passes_per_turn": 1, "extra_model": "CPU BM25 + 4-shot contrastive ICL", "needs_fit_data": True},
        "059": {"passes_per_turn": 1, "extra_model": "CPU BM25 + 4-shot delex ICL", "needs_fit_data": True},
        "060": {"passes_per_turn": 1, "extra_model": "CPU set-cover + 4-shot ICL", "needs_fit_data": True},
        "061": {"passes_per_turn": 3, "extra_model": "roberta-large-mnli (per-slot avg ~3)", "needs_fit_data": False},
        "062": {"passes_per_turn": 2, "extra_model": "roberta-large-mnli (2 competing hyps)", "needs_fit_data": False},
        "063": {"passes_per_turn": 2, "extra_model": "none (proposed + 1-slot foil call)", "needs_fit_data": False},
        "064": {"passes_per_turn": 8, "extra_model": "roberta-large-mnli (turn x slot matrix)", "needs_fit_data": False},
        "065": {"passes_per_turn": 3, "extra_model": "roberta-large-mnli (3-way N/C gate)", "needs_fit_data": False},
        "066": {"passes_per_turn": 2, "extra_model": "none (context + call-only CAD)", "needs_fit_data": False},
        "067": {"passes_per_turn": 1, "extra_model": "none (hidden states + 5 lm_head projs)", "needs_fit_data": False},
        "068": {"passes_per_turn": 2, "extra_model": "Qwen2.5-0.5B-Instruct amateur (0.5B)", "needs_fit_data": False},
        "069": {"passes_per_turn": 2, "extra_model": "none (strict + hasty amateur ICD)", "needs_fit_data": False},
        "070": {"passes_per_turn": 1, "extra_model": "all-MiniLM-L6-v2 (22M) + 4-shot MMR", "needs_fit_data": True},
    }

    rep_results = {"shortlist_ids": shortlist_ids, "sgd_replication_n": len(rep_rows), "methods": {}}
    for mid in eval_ids:
        pn, pr = load_pred_file(preds_dir / f"{mid}.jsonl")
        pn_dec = {k: v["decision"] for k, v in pn.items()}
        pr_dec = {k: v["decision"] for k, v in pr.items()}
        r_norm = paired_rates(rep_rows, pn_dec, b0_n_dec, boot)
        r_rev = paired_rates(rep_rows, pr_dec, b0_r_dec, boot)
        mc = matched_coverage_control(rep_rows, pn_dec, b0_n_dec, b0_n_sc)
        swap_c = float(sum(1 for r in rep_rows if pn_dec[r["id"]] == pr_dec[r["id"]]) / len(rep_rows))
        rep_results["methods"][mid] = {
            "name": prereg[mid]["name"] if mid in prereg else mid,
            "sgd_replication_normal": r_norm,
            "sgd_replication_reversed": r_rev,
            "worst_coding_J": float(min(r_norm["youden_J"], r_rev["youden_J"])),
            "swap_consistency": swap_c,
            "matched_coverage_control": mc,
            "blind_suite": blind_sum.get(mid),
            "costs": cost_table.get(mid, {}),
        }
        print(
            f"REP {mid:18s} | FPR={r_norm['FPR']['rate']:.3f} (d={r_norm['FPR']['delta']:+.3f}) "
            f"FRR={r_norm['FRR']['rate']:.3f} (u95={r_norm['FRR']['new_upper95']:.3f}) "
            f"worstJ={min(r_norm['youden_J'], r_rev['youden_J']):+.3f} swap={swap_c:.3f}"
        )

    (metrics_dir / "shortlist_replication.json").write_text(json.dumps(rep_results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
