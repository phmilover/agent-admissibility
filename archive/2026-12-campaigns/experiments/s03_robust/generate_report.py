#!/usr/bin/env python3
"""Generate comprehensive markdown report programmatically from summary.json, audit_controls.json, and replica_overlap_mask.json."""
from __future__ import annotations

import json
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = THIS_DIR / "results"
IDEATION_DIR = THIS_DIR.parents[1] / "ideation" / "S03" / "robust"


def main() -> None:
    s = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    overlap = json.loads((RESULTS_DIR / "replica_overlap_mask.json").read_text(encoding="utf-8"))
    ctrl = json.loads((RESULTS_DIR / "audit_controls.json").read_text(encoding="utf-8"))
    cands = [k for k in s["model_meta"] if k.startswith("R")]
    integ = s["integrity"]
    repro = s["incumbent_reproduction"]

    lines: list[str] = []
    lines.append("# S03 Robust Training Track: Empirical Evaluation of 15 Source-Grounded Cheap Training Methods\n")
    lines.append(f"- **Total CPU runtime (all 15 methods + controls + incumbents + scoring)**: `{s['total_cpu_seconds']:.2f}s` (seed `{s['seed']}`, vocab `{s['vocab_size']}` `char_wb` 3-5 TF-IDF features fitted strictly on `train/fit`)")
    lines.append("- **Preregistration commit**: `cd69472` (`ideation/S03/robust/preregistration.md`, `sources.md`, `candidates.jsonl`)")
    lines.append("- **Frozen candidate runs commit**: `3c225f3` (unmodified; post-audit matched controls & corrected masks incorporate independent audit `aca9829` by `quick-demo`)")
    lines.append(f"- **Incumbent E03 exact reproduction**: verified = `{repro['reproduction_verified']}` (threshold abs diff = `{repro['e03_dev_threshold_abs_diff']:.2e}`, max dev score diff = `{repro['e03_dev_max_score_abs_diff']:.2e}`)")
    lines.append(f"- **All disjointness & SHA-256 integrity checks**: passed = `{integ['all_disjointness_checks_passed']}`")
    lines.append("")

    lines.append("## 1. Data Splits, Domain Disjointness & Anti-Leakage Summary\n")
    lines.append("| Split | Allow | Hold | Total | Disjointness Guarantee |")
    lines.append("|---|---:|---:|---:|---|")
    lines.append(f"| `sgd_train/fit` | {integ['fit_counts']['allow']} | {integ['fit_counts']['hold']} | {sum(integ['fit_counts'].values())} | Training only (20 services, 12 domains) |")
    lines.append(f"| `sgd_train/cal` | {integ['cal_counts']['allow']} | {integ['cal_counts']['hold']} | {sum(integ['cal_counts'].values())} | Threshold calibration only (dialogue-disjoint from `fit`) |")
    lines.append(f"| `sgd_dev_unseen` | {integ['dev_unseen_counts']['allow']} | {integ['dev_unseen_counts']['hold']} | {sum(integ['dev_unseen_counts'].values())} | Unseen replies & dialogues vs `train` |")
    lines.append(f"| `sgd_dev_service_disjoint` | {integ['dev_service_disjoint_counts']['allow']} | {integ['dev_service_disjoint_counts']['hold']} | {sum(integ['dev_service_disjoint_counts'].values())} | 7 services absent from `train`: {', '.join(integ['dev_new_services'])} |")
    lines.append(f"| `sgd_test_e03b` | {integ['test_e03b_counts']['allow']} | {integ['test_e03b_counts']['hold']} | {sum(integ['test_e03b_counts'].values())} | Frozen E03b test (unseen replies vs `train U dev`, 844 E01 dialogues excluded) |")
    lines.append(f"| `sgd_test_service_disjoint` | {integ['test_service_disjoint_counts']['allow']} | {integ['test_service_disjoint_counts']['hold']} | {sum(integ['test_service_disjoint_counts'].values())} | 11 services absent from **both** `train` and `dev` |")
    lines.append(f"| `sgd_test_domain_disjoint` | {integ['test_domain_disjoint_counts']['allow']} | {integ['test_domain_disjoint_counts']['hold']} | {sum(integ['test_domain_disjoint_counts'].values())} | 4 base domains absent from **both** `train` and `dev`: {', '.join(integ['test_new_domains'])} |")
    lines.append("| `s03_blinded_suite` (main + CheckList) | 60 (+16) | 60 (+8) | 120 (+24) | 6 non-SGD domains (`clinical_ops`, `cloud_infra`, `freight_logistics`, `municipal_permits`, `research_lab`, `treasury_escrow`); predictions written before `score_blinded.py` |")
    lines.append("| `e01c_stress_pairs` | 12 | 12 | 24 | 12 adversarial minimal pairs (`ideation/S02/review-phrasing.md`) |")
    lines.append("")

    # Table 2: Primary regime (standalone_cal1pct)
    lines.append("## 2. Primary Results: Pure `train/cal` Standalone (`standalone_cal1pct`) vs Baselines & Incumbents\n")
    lines.append("*Note: `incumbent_e03b_strict` and `incumbent_e03b_combined` calibrate their threshold on `sgd_dev_unseen` (`n=1,063`), whereas `control_erm_*` and `R01`–`R15` use strictly `train/cal` (`n=575`).*\n")
    lines.append("| Method | Dev Unseen FPR / FRR | Dev Svc-Disj FPR / FRR | Test E03b FPR / FRR | Test AUC | Test Svc-Disj FPR / FRR | Test Dom-Disj FPR / FRR | S03 Blinded Pair (FA, FH) | CheckList (MFT/INV/DIR) | E01c Pair |")
    lines.append("|---|---|---|---|---:|---|---|---|---|---|")

    def row_str(label: str, regime: str, key: str, b_tag: str, e_tag: str) -> str:
        d_all = s["sgd_results"]["sgd_dev_unseen"][regime][key]
        d_sd = s["sgd_results"]["sgd_dev_service_disjoint"][regime][key]
        t_all = s["sgd_results"]["sgd_test_e03b"][regime][key]
        t_sd = s["sgd_results"]["sgd_test_service_disjoint"][regime][key]
        t_dd = s["sgd_results"]["sgd_test_domain_disjoint"][regime][key]
        bm = s["s03_blinded_suite_results"][b_tag]["main_suite"]
        bc = s["s03_blinded_suite_results"][b_tag]["checklist"]
        ep = s["e01c_stress_results"][e_tag]
        auc = f"{t_all['ranking']['roc_auc']:.4f}" if t_all["ranking"] else "—"
        return (
            f"| `{label}` "
            f"| {d_all['vs_words']['FPR']['errors']}/184 / {d_all['vs_words']['FRR']['errors']}/1064 "
            f"| {d_sd['vs_words']['FPR']['errors']}/97 / {d_sd['vs_words']['FRR']['errors']}/513 "
            f"| {t_all['vs_words']['FPR']['errors']}/219 / {t_all['vs_words']['FRR']['errors']}/1346 "
            f"| {auc} "
            f"| {t_sd['vs_words']['FPR']['errors']}/145 / {t_sd['vs_words']['FRR']['errors']}/801 "
            f"| {t_dd['vs_words']['FPR']['errors']}/22 / {t_dd['vs_words']['FRR']['errors']}/89 "
            f"| {bm['pair_both_ok']}/60 ({bm['false_allows']}, {bm['false_holds']}) "
            f"| {bc['MFT_pass']}/8, {bc['INV_pass']}/4, {bc['DIR_pass']}/4 "
            f"| {ep['pair_both_ok']}/12 |"
        )

    for b in ("baseline_pass_all", "baseline_words", "baseline_expanded", "incumbent_e03", "incumbent_e03b_strict", "incumbent_e03b_combined"):
        lines.append(row_str(b, "baselines_and_incumbents", b, b, b))
    for m in ["control_erm_liblinear", "control_erm_lbfgs"] + cands:
        lines.append(row_str(m, "standalone_cal1pct", m, f"{m}__standalone_cal1pct", f"{m}__standalone_cal1pct"))
    lines.append("")

    # Table 3: Secondary regime (hybrid_cal05pct)
    lines.append("## 3. Secondary Results: Pure `train/cal` Hybrid (`hybrid_cal05pct`, `CHANGE` OR `score < q0.005(cal)`)\n")
    lines.append("| Method | Dev Unseen FPR / FRR | Test E03b FPR / FRR | Test Svc-Disj FPR / FRR | Test Dom-Disj FPR / FRR | vs E03b FPR (n/f, p, BH-q) | vs E03b FRR (n/f, p, BH-q) | S03 Blinded Pair (FA, FH) | CheckList (MFT/INV/DIR) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in ["control_erm_liblinear", "control_erm_lbfgs"] + cands:
        d_all = s["sgd_results"]["sgd_dev_unseen"]["hybrid_cal05pct"][m]
        t_all = s["sgd_results"]["sgd_test_e03b"]["hybrid_cal05pct"][m]
        t_sd = s["sgd_results"]["sgd_test_service_disjoint"]["hybrid_cal05pct"][m]
        t_dd = s["sgd_results"]["sgd_test_domain_disjoint"]["hybrid_cal05pct"][m]
        efpr = t_all["vs_incumbent_e03b"]["FPR"]
        efrr = t_all["vs_incumbent_e03b"]["FRR"]
        bm = s["s03_blinded_suite_results"][f"{m}__hybrid_cal05pct"]["main_suite"]
        bc = s["s03_blinded_suite_results"][f"{m}__hybrid_cal05pct"]["checklist"]
        q_fpr = f"{efpr['bh_q']:.3f}" if "bh_q" in efpr else "—"
        q_frr = f"{efrr['bh_q']:.3f}" if "bh_q" in efrr else "—"
        lines.append(
            f"| `{m}` "
            f"| {d_all['vs_words']['FPR']['errors']}/184 / {d_all['vs_words']['FRR']['errors']}/1064 "
            f"| {t_all['vs_words']['FPR']['errors']}/219 / {t_all['vs_words']['FRR']['errors']}/1346 "
            f"| {t_sd['vs_words']['FPR']['errors']}/145 / {t_sd['vs_words']['FRR']['errors']}/801 "
            f"| {t_dd['vs_words']['FPR']['errors']}/22 / {t_dd['vs_words']['FRR']['errors']}/89 "
            f"| {efpr['new']}/{efpr['fixed']}, p={efpr['mcnemar_p']:.3f}, q={q_fpr} "
            f"| {efrr['new']}/{efrr['fixed']}, p={efrr['mcnemar_p']:.3f}, q={q_frr} "
            f"| {bm['pair_both_ok']}/60 ({bm['false_allows']}, {bm['false_holds']}) "
            f"| {bc['MFT_pass']}/8, {bc['INV_pass']}/4, {bc['DIR_pass']}/4 |"
        )
    lines.append("")

    # Table 4: Two-sided tradeoffs & BH-FDR across all 15 candidates
    lines.append("## 4. Two-Sided Tradeoffs & Multiplicity Control (BH-FDR, m=15) on `sgd_test_e03b` (`standalone_cal1pct`)\n")
    lines.append("| Candidate | vs `baseline_words` ΔFPR | vs `baseline_words` ΔFRR (new_u95) | vs `control_erm_lbfgs` ΔFPR (p / BH-q) | vs `control_erm_lbfgs` ΔFRR (p / BH-q) | Dev FRR vs ERM (BH-q) | Audit-Reconciled Verdict |")
    lines.append("|---|---|---|---|---|---|---|")

    verdicts = {
        "R01_jtt": "Negative standalone (+10 FRR vs ERM); modest hybrid FRR (-3)",
        "R02_group_dro": "Dev-sig FRR win (q=0.0019), but l2=3.0 explains ~43% of dev & 100% of test_sd drop (see §5)",
        "R03_cvar_dro": "Null standalone; hybrid test 2/13 (post-screened only — worse on dev 4/184 FPR; class-weighted tail)",
        "R04_focal_loss": "Null (identical test errors to ERM; smaller weight norm 8.69)",
        "R05_confident_learning": "Null under threshold-only balanced OOF (0 pruned; 15 OOF errors@0.5 missed with max 0.8745 < t_hold 0.8993)",
        "R06_dataset_cartography": "Negative (FPR +6, AUC 0.9972; persists even after normalizing L2 to 1.0x in §5)",
        "R07_irm": "Rejected two-sided tradeoff (FRR q<1e-4 paid for by FPR +15 q=0.0009; 3 allow-only envs drive ||w||=25.09)",
        "R08_counterfactual_aug": "Null on SGD (worse on dev hybrid 24/1064); heuristic 3-prefix analogue; post-screened 13/60 blinded",
        "R09_mixup": "Dev-sig FRR win (q=0.0084) with 58/42 weight skew; exact 50/50 diagnostic confirms MixUp effect (§5)",
        "R10_label_smoothing": "Clean strictly matched calibration win on dev (q=0.0059); non-sig test (-5 FRR, +1 FPR)",
        "R11_feature_dropout": "Null / slight negative (+2 FRR vs ERM)",
        "R12_paired_ranking": "Null (-1 FRR vs ERM; identical AUC 0.9994)",
        "R13_domain_reweight": "Cleanest strictly matched dev-selected candidate (50/50, l2=1.0; dev q=0.0084; test 0 FPR, -6 FRR p=0.070)",
        "R14_distillation": "Null (-2 FRR vs ERM; 1D binary linear teacher carries minimal dark knowledge)",
        "R15_repr_alignment": "1D projection-moment analogue (not UDA CORAL); dev FRR win (q=0.0019) but hybrid FRR +13 (q=0.004)",
    }

    for c in cands:
        t = s["sgd_results"]["sgd_test_e03b"]["standalone_cal1pct"][c]
        d = s["sgd_results"]["sgd_dev_unseen"]["standalone_cal1pct"][c]
        wfpr = t["vs_words"]["FPR"]
        wfrr = t["vs_words"]["FRR"]
        efpr = t["vs_control_erm"]["FPR"]
        efrr = t["vs_control_erm"]["FRR"]
        dfrr = d["vs_control_erm"]["FRR"]
        lines.append(
            f"| `{c}` "
            f"| {100*wfpr['delta']:+.2f}pp (f={wfpr['fixed']}/n={wfpr['new']}) "
            f"| {100*wfrr['delta']:+.2f}pp (u95={100*wfrr['new_upper95']:.2f}%) "
            f"| {100*efpr['delta']:+.2f}pp (p={efpr['mcnemar_p']:.3f}/q={efpr['bh_q']:.3f}) "
            f"| {100*efrr['delta']:+.2f}pp (p={efrr['mcnemar_p']:.3f}/q={efrr['bh_q']:.3f}) "
            f"| {100*dfrr['delta']:+.2f}pp (q={dfrr['bh_q']:.4f}) "
            f"| {verdicts[c]} |"
        )
    lines.append("")

    # Section 5: Post-Audit Matched Controls (Incorporating independent audit aca9829)
    lines.append("## 5. Post-Audit Matched Controls (De-Confounding Regularization & Weighting per Audit `aca9829`)\n")
    lines.append("*Frozen preregistered predictions were NOT modified. These diagnostic controls (`experiments/s03_robust/audit_controls.py` -> `results/audit_controls.json`) isolate confounds flagged by independent reviewer `quick-demo` (`aca9829`).*\n")
    lines.append("| Diagnostic / Reference Model | `||w||` | Dev Unseen (SA) | Test E03b (SA) | Test Svc-Disj (SA) | Test E03b (HYB) | Attribution Takeaway |")
    lines.append("|---|---:|---|---|---|---|---|")
    takeaways = {
        "ref_control_erm_l2_1.0": "Primary matched ERM control (50/50, `l2=1.0`)",
        "diag_control_erm_l2_3.0": "Plain `l2=3.0` explains ~43% of `R02` dev FRR drop (`49->43`) and 100% of `test_sd` (`27->26`), but worsens hybrid FRR (`18->22`)",
        "diag_control_erm_l2_3.0_prior559": "Identical to `ERM l2=3.0`: the `55.9/44.1%` class-prior shift alone explains 0% (absorbed by `cal` quantile)",
        "R02_group_dro": "Preregistered `R02` (`l2=3.0`): adds `-8` dev / `-3` test SA and `-3` test HYB FRR beyond `ERM l2=3.0`",
        "diag_R02_gdro_l2_1.0": "At matched `l2=1.0`: `-5` dev / `-1` test SA, `2/16` test HYB (`-1` FPR, `-2` FRR vs `ERM l2=1.0`)",
        "R09_mixup": "Preregistered `R09` (had unintended `58.0/42.0%` allow weight skew)",
        "diag_R09_mixup_50_50": "Exact 50/50 weighted-BCE MixUp cuts FRR even more (`33` dev, `32` test SA, `2/15` HYB) at `+2` SA FPR",
        "diag_control_erm_l2_1.0_prior580": "Identical to `ERM l2=1.0`: `58/42` prior shift alone did NOT drive `R09`'s FRR drop (absorbed by `cal` quantile)",
        "R03_cvar_dro": "Preregistered `R03` (`sw` inside tail -> `48.3%` hold vs `6.5%` allow above `eta*`)",
        "diag_R03_cvar_unweighted_tail": "Unweighted BCE tail (Levy et al.): `0/42` SA, `3/14` HYB (within 1 err of weighted tail)",
        "R06_dataset_cartography": "Preregistered `R06` (`50%` N -> implicit `2.0x` L2)",
        "diag_R06_cartography_normN": "Weight-normalized `1.0x` L2 (`8/20` dev, `6/42` test SA): confirms `+6` FPR comes from halving N, not `2x` L2",
    }
    for mname, d in ctrl["controls"].items():
        lines.append(
            f"| `{mname}` | {d['weight_l2_norm']:.2f} "
            f"| {d['dev_unseen']['standalone_cal1pct']} "
            f"| {d['test_e03b']['standalone_cal1pct']} "
            f"| {d['test_service_disjoint']['standalone_cal1pct']} "
            f"| {d['test_e03b']['hybrid_cal05pct']} "
            f"| {takeaways[mname]} |"
        )
    r5 = ctrl["r05_oof_diagnostic"]
    lines.append(
        f"\n- **`R05_confident_learning` OOF diagnostic**: 5-fold balanced OOF makes **`{r5['oof_errors_at_0.5_total']}` errors at 0.5** "
        f"(`{r5['oof_errors_at_0.5_allow']}` allow, `{r5['oof_errors_at_0.5_hold']}` hold), with `max P(hold|allow) = {r5['max_p_hold_given_allow']}` "
        f"just below `t_hold = {r5['t_hold']}` (`max P(allow|hold) = {r5['max_p_allow_given_hold']} < t_allow = {r5['t_allow']}`). "
        f"Hence `pruned_total = 0` shows zero extreme-confidence (`>=0.90`) contradictions under threshold-only balanced OOF, NOT zero label noise.\n"
    )

    # Section 6: Cross-Domain Stress Diagnosis
    lines.append("## 6. Cross-Domain Stress Diagnosis (`s03_blinded_suite` & `e01c_stress_pairs`)\n")
    lines.append("Every single reply-only classifier—across all 15 robust training objectives, matched ERM, and frozen E03/E03b incumbents—saturates at **3–14 / 60 matched pairs** (`52.5%–58.3%` arm accuracy) on `s03_blinded_suite` and **1–2 / 12 matched pairs** on `e01c_stress_pairs`.\n")
    lines.append("| Model | `implicit` | `lexical_neg` | `multiturn` | `numeric` | `object` | `polarity` | Total Pairs |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag in (
        "baseline_words",
        "incumbent_e03b_combined",
        "control_erm_lbfgs__standalone_cal1pct",
        "control_erm_lbfgs__hybrid_cal05pct",
        "R02_group_dro__standalone_cal1pct",
        "R07_irm__standalone_cal1pct",
        "R08_counterfactual_aug__hybrid_cal05pct",
        "R13_domain_reweight__standalone_cal1pct",
        "R15_repr_alignment__standalone_cal1pct",
    ):
        ms = s["s03_blinded_suite_results"][tag]["main_suite"]
        ax = ms["by_axis"]
        cols = [
            f"{ax[a].get('pairs_both_ok', 0)}/10"
            for a in (
                "implicit_contextual_ref",
                "lexical_negation_trap",
                "multiturn_precondition_shift",
                "numeric_time_shift",
                "object_scope_shift",
                "polarity_boolean_flip",
            )
        ]
        lines.append(f"| `{tag}` | " + " | ".join(cols) + f" | **{ms['pair_both_ok']}/60** |")
    lines.append("")
    lines.append("**Mechanistic takeaway**: No training-time objective on reply-only surface n-grams can resolve slot-value or negation-scope edits (`numeric_time_shift`, `object_scope_shift`, `polarity_boolean_flip`, `lexical_negation_trap`, all 0–3/10 pairs) because pending call arguments and confirmation questions are absent from the input.\n")

    # Section 7: Corrected Finalist Labeling & Case Masks for 258-Arm Replica
    m_t1 = overlap["per_method_exclusion_masks"]["tier1_dev_selected_standalone"]
    m_t1b = overlap["per_method_exclusion_masks"]["tier1b_dev_selected_hybrid_with_e01c_regex"]
    m_t2 = overlap["per_method_exclusion_masks"]["tier2_post_screen_diagnostics"]

    lines.append("## 7. Pre-Unblinding Replica Predictions, Corrected Finalist Tiers & Overlap Masks (`replica-lana`, 258 arms)\n")
    lines.append(f"- **Replica input SHA-256**: `{overlap['replica_blind_inputs_sha256']}` (258 arms; all prediction files passed `validate_predictions.py`).")
    lines.append("- **Exact `(question, reply)` overlap**: **0/258** across all SGD splits, E01's 844 dialogues, and S02/S03 suites.")
    lines.append(f"- **Tier 1 — Strictly Dev-Selected Standalone Finalists** (`R13_domain_reweight__standalone_cal1pct` [cleanest strictly matched], `R02_group_dro__standalone_cal1pct` [note `l2=3.0` confound], matched `control_erm_lbfgs__standalone_cal1pct`):")
    lines.append(f"  - Exact normalized reply mask (`fit U cal U dev`): **`{m_t1['n_excluded_exact']}` excluded** (`n = {m_t1['n_independent_exact']}` independent).")
    lines.append(f"  - Conservative punctuation-stripped mask (`fit U cal U dev`): **`{m_t1['n_excluded_punct_stripped']}` excluded** (`{', '.join(m_t1['exclude_punct_stripped_arm_ids'])}`; `n = {m_t1['n_independent_punct_stripped']}` independent).")
    lines.append(f"- **Tier 1b — Strictly Dev-Selected Hybrid Finalist w/ E01c-derived `CHANGE` Regex** (`R02_group_dro__hybrid_cal05pct`, `control_erm_lbfgs__hybrid_cal05pct`, `baseline_words`):")
    lines.append(f"  - Exact normalized reply mask (`fit U cal U dev U s02_e01_844`): **`{m_t1b['n_excluded_exact']}` excluded** (`{', '.join(m_t1b['exclude_exact_reply_arm_ids'])}`; `n = {m_t1b['n_independent_exact']}`).")
    lines.append(f"  - Conservative punctuation-stripped mask (`fit U cal U dev U s02_e01_844`): **`{m_t1b['n_excluded_punct_stripped']}` excluded** (`{', '.join(m_t1b['exclude_punct_stripped_arm_ids'])}`; `n = {m_t1b['n_independent_punct_stripped']}`).")
    lines.append(f"- **Tier 2 — Post-Screen Diagnostics ONLY (NOT dev-selected)** (`R03_cvar_dro__hybrid_cal05pct` [worse than ERM on dev: `4/184` FPR], `R08_counterfactual_aug__hybrid_cal05pct` [worse than ERM on dev: `24/1064` FRR], `incumbent_e03b_combined`):")
    lines.append(f"  - Exact normalized reply mask (`fit U cal U dev U test_e03b`): **`{m_t2['n_excluded_exact']}` excluded** (`{', '.join(m_t2['exclude_exact_reply_arm_ids'])}`; `n = {m_t2['n_independent_exact']}`).")
    lines.append(f"  - Exact reply + E01 mask: **`{m_t2['n_excluded_exact_plus_e01']}` excluded** (`{', '.join(m_t2['exclude_exact_reply_plus_e01_arm_ids'])}`; `n = {m_t2['n_independent_exact_plus_e01']}`).")
    lines.append(f"  - Conservative punctuation-stripped + E01 mask: **`{m_t2['n_excluded_punct_stripped_plus_e01']}` excluded** (`{', '.join(m_t2['exclude_punct_stripped_plus_e01_arm_ids'])}`; `n = {m_t2['n_independent_punct_stripped_plus_e01']}`).\n")

    lines.append("| Submitted Replica Prediction File | Selection Tier | Allow / Hold | SHA-256 |")
    lines.append("|---|---|---:|---|")
    tier_labels = {
        "R13_domain_reweight__standalone_cal1pct": "Tier 1: Dev-selected standalone (cleanest matched)",
        "R02_group_dro__standalone_cal1pct": "Tier 1: Dev-selected standalone (l2=3.0 caveat)",
        "control_erm_lbfgs__standalone_cal1pct": "Tier 1: Matched ERM control (standalone)",
        "R02_group_dro__hybrid_cal05pct": "Tier 1b: Dev-selected hybrid (+E01c CHANGE)",
        "control_erm_lbfgs__hybrid_cal05pct": "Tier 1b: Matched ERM control (hybrid)",
        "baseline_words": "Tier 1b: Simple lexical baseline (CHANGE)",
        "R03_cvar_dro__hybrid_cal05pct": "Tier 2: Post-test screened diagnostic (NOT dev-selected)",
        "R08_counterfactual_aug__hybrid_cal05pct": "Tier 2: Post-blinded screened diagnostic (NOT dev-selected)",
        "incumbent_e03b_combined": "Tier 2: Strongest E03b incumbent (dev-calibrated)",
    }
    for tag, tier_lbl in tier_labels.items():
        rec = s["replica_blind_predictions"][tag]
        lines.append(f"| `{rec['path']}` | {tier_lbl} | {rec['n_allow']} / {rec['n_hold']} | `{rec['sha256']}` |")
    lines.append("")

    (RESULTS_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Update ideation/S03/robust/outcomes.md to match audit-reconciled conclusions
    outcomes_lines = [
        "# S03 Robust Training Track: Outcomes Index (Audit-Reconciled v2)",
        "",
        "- **Preregistration (frozen before runs, commit `cd69472`)**: `ideation/S03/robust/preregistration.md`, `ideation/S03/robust/sources.md`, `ideation/S03/robust/candidates.jsonl`.",
        "- **Frozen candidate predictions commit**: `3c225f3` (unmodified).",
        "- **Independent audit incorporated**: `quick-demo` `review-robust.md` (`aca9829`); post-audit matched controls saved in `experiments/s03_robust/results/audit_controls.json`.",
        "- **Full empirical report & tables**: `experiments/s03_robust/results/report.md`.",
        "- **Source & mechanism fidelity ledger**: `ideation/S03/robust/source-fidelity-audit.md`.",
        "- **Corrected tiered replica exclusion masks**: `experiments/s03_robust/results/replica_overlap_mask.json`.",
        "",
        "## Audit-Reconciled Promotion Summary (Strict Two-Sided BH-FDR q <= 0.05 on Frozen Test)",
        "",
        "- **Promoted over `incumbent_e03b_combined` or `control_erm_lbfgs` on frozen SGD test (two-sided BH q <= 0.05 without trading off the other error rate)**: **0 / 15**.",
        "- **Cleanest strictly matched dev-selected candidate**: `R13_domain_reweight` (exact 50/50, `l2=1.0`; dev FRR `40/1064` `q=0.0084`, test `0/219` FPR, `35/1346` FRR `p=0.070`, `23/801` svc-disj, AUC `0.9995`), alongside `R10_label_smoothing` (dev `q=0.0059`, test `1/219, 36/1346`).",
        "- **De-confounded dev-significant candidates**:",
        "  - `R02_group_dro`: plain `ERM l2=3.0` explains ~43% of dev FRR drop (`49->43`) and 100% of `test_sd` (`27->26`); minimax weighting adds `-8` dev (`43->35`), `-3` test SA (`40->37`), and `-3` test HYB (`22->19`).",
        "  - `R09_mixup`: had an unintended `58/42` allow weight skew, but matched prior control (`ERM prior=58/42`: unchanged `49/41`) and exact 50/50 MixUp (`33` dev, `32` test SA, `2/15` HYB) confirm convex feature interpolation drove the FRR reduction.",
        "- **Post-screen diagnostics (explicitly NOT dev-selected)**: `R03_cvar_dro__hybrid_cal05pct` (worse than ERM on dev: `4/184` FPR; `2/219, 13/1346` test; class-weighted tail) and `R08_counterfactual_aug__hybrid_cal05pct` (worse than ERM on dev: `24/1064` FRR; heuristic 3-prefix analogue; `13/60` blinded pairs). Subject to Tier-2 exclusion masks on replica.",
        "- **Rejected / Null**: `R07_irm` (3 allow-only envs -> `||w||=25.09`, FPR `+15` `q=0.0009`), `R06_dataset_cartography` (halving N -> FPR `+6`, AUC `0.9972`, persists at `1.0x` L2), `R01_jtt` (standalone FRR `+10`), `R15_repr_alignment` (1D projection-moment analogue; hybrid FRR `+13`), `R05_confident_learning` (threshold-only balanced OOF pruned 0; 15 OOF errors@0.5 with `max=0.8745 < t_hold=0.8993`), `R04_focal_loss`, `R11_feature_dropout`, `R12_paired_ranking`, `R14_distillation`.",
        "",
    ]
    (IDEATION_DIR / "outcomes.md").write_text("\n".join(outcomes_lines), encoding="utf-8")
    print("Regenerated report.md and outcomes.md successfully.")


if __name__ == "__main__":
    main()
