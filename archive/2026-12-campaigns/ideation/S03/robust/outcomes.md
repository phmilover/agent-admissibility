# S03 Robust Training Track: Outcomes Index (Audit-Reconciled v2)

- **Preregistration (frozen before runs, commit `cd69472`)**: `ideation/S03/robust/preregistration.md`, `ideation/S03/robust/sources.md`, `ideation/S03/robust/candidates.jsonl`.
- **Frozen candidate predictions commit**: `3c225f3` (unmodified).
- **Independent audit incorporated**: `quick-demo` `review-robust.md` (`aca9829`); post-audit matched controls saved in `experiments/s03_robust/results/audit_controls.json`.
- **Full empirical report & tables**: `experiments/s03_robust/results/report.md`.
- **Source & mechanism fidelity ledger**: `ideation/S03/robust/source-fidelity-audit.md`.
- **Corrected tiered replica exclusion masks**: `experiments/s03_robust/results/replica_overlap_mask.json`.

## Audit-Reconciled Promotion Summary (Strict Two-Sided BH-FDR q <= 0.05 on Frozen Test)

- **Promoted over `incumbent_e03b_combined` or `control_erm_lbfgs` on frozen SGD test (two-sided BH q <= 0.05 without trading off the other error rate)**: **0 / 15**.
- **Cleanest strictly matched dev-selected candidate**: `R13_domain_reweight` (exact 50/50, `l2=1.0`; dev FRR `40/1064` `q=0.0084`, test `0/219` FPR, `35/1346` FRR `p=0.070`, `23/801` svc-disj, AUC `0.9995`), alongside `R10_label_smoothing` (dev `q=0.0059`, test `1/219, 36/1346`).
- **De-confounded dev-significant candidates**:
  - `R02_group_dro`: plain `ERM l2=3.0` explains ~43% of dev FRR drop (`49->43`) and 100% of `test_sd` (`27->26`); minimax weighting adds `-8` dev (`43->35`), `-3` test SA (`40->37`), and `-3` test HYB (`22->19`).
  - `R09_mixup`: had an unintended `58/42` allow weight skew, but matched prior control (`ERM prior=58/42`: unchanged `49/41`) and exact 50/50 MixUp (`33` dev, `32` test SA, `2/15` HYB) confirm convex feature interpolation drove the FRR reduction.
- **Post-screen diagnostics (explicitly NOT dev-selected)**: `R03_cvar_dro__hybrid_cal05pct` (worse than ERM on dev: `4/184` FPR; `2/219, 13/1346` test; class-weighted tail) and `R08_counterfactual_aug__hybrid_cal05pct` (worse than ERM on dev: `24/1064` FRR; heuristic 3-prefix analogue; `13/60` blinded pairs). Subject to Tier-2 exclusion masks on replica.
- **Rejected / Null**: `R07_irm` (3 allow-only envs -> `||w||=25.09`, FPR `+15` `q=0.0009`), `R06_dataset_cartography` (halving N -> FPR `+6`, AUC `0.9972`, persists at `1.0x` L2), `R01_jtt` (standalone FRR `+10`), `R15_repr_alignment` (1D projection-moment analogue; hybrid FRR `+13`), `R05_confident_learning` (threshold-only balanced OOF pruned 0; 15 OOF errors@0.5 with `max=0.8745 < t_hold=0.8993`), `R04_focal_loss`, `R11_feature_dropout`, `R12_paired_ranking`, `R14_distillation`.
