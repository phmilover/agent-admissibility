# S03 Robust Training Track: Empirical Evaluation of 15 Source-Grounded Cheap Training Methods

- **Total CPU runtime (all 15 methods + controls + incumbents + scoring)**: `10.88s` (seed `7241`, vocab `7560` `char_wb` 3-5 TF-IDF features fitted strictly on `train/fit`)
- **Preregistration commit**: `cd69472` (`ideation/S03/robust/preregistration.md`, `sources.md`, `candidates.jsonl`)
- **Frozen candidate runs commit**: `3c225f3` (unmodified; post-audit matched controls & corrected masks incorporate independent audit `aca9829` by `quick-demo`)
- **Incumbent E03 exact reproduction**: verified = `True` (threshold abs diff = `2.22e-15`, max dev score diff = `5.33e-15`)
- **All disjointness & SHA-256 integrity checks**: passed = `True`

## 1. Data Splits, Domain Disjointness & Anti-Leakage Summary

| Split | Allow | Hold | Total | Disjointness Guarantee |
|---|---:|---:|---:|---|
| `sgd_train/fit` | 2142 | 294 | 2436 | Training only (20 services, 12 domains) |
| `sgd_train/cal` | 575 | 76 | 651 | Threshold calibration only (dialogue-disjoint from `fit`) |
| `sgd_dev_unseen` | 1064 | 184 | 1248 | Unseen replies & dialogues vs `train` |
| `sgd_dev_service_disjoint` | 513 | 97 | 610 | 7 services absent from `train`: Alarm_1, Banks_2, Homes_1, Hotels_4, Media_2, Restaurants_2, Services_4 |
| `sgd_test_e03b` | 1346 | 219 | 1565 | Frozen E03b test (unseen replies vs `train U dev`, 844 E01 dialogues excluded) |
| `sgd_test_service_disjoint` | 801 | 145 | 946 | 11 services absent from **both** `train` and `dev` |
| `sgd_test_domain_disjoint` | 89 | 22 | 111 | 4 base domains absent from **both** `train` and `dev`: Messaging, Movies, Payment, Trains |
| `s03_blinded_suite` (main + CheckList) | 60 (+16) | 60 (+8) | 120 (+24) | 6 non-SGD domains (`clinical_ops`, `cloud_infra`, `freight_logistics`, `municipal_permits`, `research_lab`, `treasury_escrow`); predictions written before `score_blinded.py` |
| `e01c_stress_pairs` | 12 | 12 | 24 | 12 adversarial minimal pairs (`ideation/S02/review-phrasing.md`) |

## 2. Primary Results: Pure `train/cal` Standalone (`standalone_cal1pct`) vs Baselines & Incumbents

*Note: `incumbent_e03b_strict` and `incumbent_e03b_combined` calibrate their threshold on `sgd_dev_unseen` (`n=1,063`), whereas `control_erm_*` and `R01`–`R15` use strictly `train/cal` (`n=575`).*

| Method | Dev Unseen FPR / FRR | Dev Svc-Disj FPR / FRR | Test E03b FPR / FRR | Test AUC | Test Svc-Disj FPR / FRR | Test Dom-Disj FPR / FRR | S03 Blinded Pair (FA, FH) | CheckList (MFT/INV/DIR) | E01c Pair |
|---|---|---|---|---:|---|---|---|---|---|
| `baseline_pass_all` | 184/184 / 0/1064 | 97/97 / 0/513 | 219/219 / 0/1346 | — | 145/145 / 0/801 | 22/22 / 0/89 | 0/60 (60, 0) | 4/8, 4/4, 0/4 | 0/12 |
| `baseline_words` | 35/184 / 1/1064 | 14/97 / 1/513 | 43/219 / 2/1346 | — | 31/145 / 1/801 | 2/22 / 0/89 | 7/60 (48, 7) | 8/8, 4/4, 1/4 | 2/12 |
| `baseline_expanded` | 22/184 / 9/1064 | 7/97 / 4/513 | 22/219 / 12/1346 | — | 17/145 / 4/801 | 0/22 / 1/89 | 6/60 (45, 11) | 8/8, 4/4, 1/4 | 2/12 |
| `incumbent_e03` | 1/184 / 49/1064 | 0/97 / 41/513 | 0/219 / 41/1346 | 0.9994 | 0/145 / 27/801 | 0/22 / 2/89 | 3/60 (5, 52) | 6/8, 3/4, 0/4 | 1/12 |
| `incumbent_e03b_strict` | 3/184 / 6/1064 | 1/97 / 5/513 | 4/219 / 9/1346 | 0.9994 | 3/145 / 6/801 | 1/22 / 0/89 | 14/60 (24, 27) | 8/8, 4/4, 2/4 | 2/12 |
| `incumbent_e03b_combined` | 3/184 / 6/1064 | 1/97 / 5/513 | 3/219 / 11/1346 | 0.9994 | 3/145 / 7/801 | 1/22 / 0/89 | 14/60 (23, 28) | 8/8, 4/4, 2/4 | 2/12 |
| `control_erm_liblinear` | 1/184 / 49/1064 | 0/97 / 41/513 | 0/219 / 41/1346 | 0.9994 | 0/145 / 27/801 | 0/22 / 2/89 | 3/60 (5, 52) | 6/8, 3/4, 0/4 | 1/12 |
| `control_erm_lbfgs` | 1/184 / 49/1064 | 0/97 / 41/513 | 0/219 / 41/1346 | 0.9994 | 0/145 / 27/801 | 0/22 / 2/89 | 3/60 (5, 52) | 6/8, 3/4, 0/4 | 1/12 |
| `R01_jtt` | 2/184 / 55/1064 | 0/97 / 44/513 | 0/219 / 51/1346 | 0.9993 | 0/145 / 30/801 | 0/22 / 1/89 | 6/60 (6, 51) | 6/8, 3/4, 0/4 | 1/12 |
| `R02_group_dro` | 1/184 / 35/1064 | 0/97 / 28/513 | 0/219 / 37/1346 | 0.9994 | 0/145 / 26/801 | 0/22 / 2/89 | 5/60 (5, 50) | 6/8, 3/4, 0/4 | 2/12 |
| `R03_cvar_dro` | 1/184 / 45/1064 | 0/97 / 35/513 | 1/219 / 41/1346 | 0.9995 | 1/145 / 27/801 | 0/22 / 1/89 | 5/60 (7, 50) | 6/8, 3/4, 0/4 | 1/12 |
| `R04_focal_loss` | 1/184 / 51/1064 | 0/97 / 42/513 | 0/219 / 41/1346 | 0.9994 | 0/145 / 27/801 | 0/22 / 2/89 | 4/60 (5, 52) | 6/8, 3/4, 0/4 | 1/12 |
| `R05_confident_learning` | 1/184 / 49/1064 | 0/97 / 41/513 | 0/219 / 41/1346 | 0.9994 | 0/145 / 27/801 | 0/22 / 2/89 | 3/60 (5, 52) | 6/8, 3/4, 0/4 | 1/12 |
| `R06_dataset_cartography` | 8/184 / 19/1064 | 4/97 / 13/513 | 6/219 / 41/1346 | 0.9972 | 4/145 / 32/801 | 1/22 / 3/89 | 8/60 (11, 44) | 4/8, 3/4, 1/4 | 1/12 |
| `R07_irm` | 7/184 / 3/1064 | 3/97 / 1/513 | 15/219 / 10/1346 | 0.9976 | 11/145 / 6/801 | 2/22 / 0/89 | 10/60 (39, 12) | 7/8, 4/4, 0/4 | 1/12 |
| `R08_counterfactual_aug` | 1/184 / 46/1064 | 0/97 / 38/513 | 1/219 / 40/1346 | 0.9990 | 1/145 / 26/801 | 0/22 / 2/89 | 5/60 (6, 50) | 7/8, 3/4, 0/4 | 1/12 |
| `R09_mixup` | 1/184 / 40/1064 | 0/97 / 32/513 | 1/219 / 34/1346 | 0.9994 | 1/145 / 24/801 | 0/22 / 1/89 | 4/60 (6, 50) | 7/8, 4/4, 0/4 | 1/12 |
| `R10_label_smoothing` | 1/184 / 39/1064 | 0/97 / 31/513 | 1/219 / 36/1346 | 0.9993 | 1/145 / 26/801 | 0/22 / 2/89 | 4/60 (6, 50) | 6/8, 3/4, 0/4 | 1/12 |
| `R11_feature_dropout` | 1/184 / 49/1064 | 0/97 / 41/513 | 0/219 / 43/1346 | 0.9994 | 0/145 / 29/801 | 0/22 / 2/89 | 4/60 (5, 51) | 6/8, 3/4, 0/4 | 1/12 |
| `R12_paired_ranking` | 1/184 / 45/1064 | 0/97 / 37/513 | 0/219 / 40/1346 | 0.9994 | 0/145 / 27/801 | 0/22 / 2/89 | 3/60 (5, 52) | 6/8, 3/4, 0/4 | 1/12 |
| `R13_domain_reweight` | 1/184 / 40/1064 | 0/97 / 33/513 | 0/219 / 35/1346 | 0.9995 | 0/145 / 23/801 | 0/22 / 2/89 | 4/60 (5, 51) | 6/8, 3/4, 0/4 | 1/12 |
| `R14_distillation` | 1/184 / 42/1064 | 0/97 / 34/513 | 0/219 / 39/1346 | 0.9993 | 0/145 / 26/801 | 0/22 / 2/89 | 4/60 (5, 51) | 6/8, 4/4, 0/4 | 1/12 |
| `R15_repr_alignment` | 2/184 / 33/1064 | 0/97 / 24/513 | 2/219 / 35/1346 | 0.9993 | 1/145 / 22/801 | 0/22 / 1/89 | 8/60 (11, 44) | 7/8, 3/4, 1/4 | 1/12 |

## 3. Secondary Results: Pure `train/cal` Hybrid (`hybrid_cal05pct`, `CHANGE` OR `score < q0.005(cal)`)

| Method | Dev Unseen FPR / FRR | Test E03b FPR / FRR | Test Svc-Disj FPR / FRR | Test Dom-Disj FPR / FRR | vs E03b FPR (n/f, p, BH-q) | vs E03b FRR (n/f, p, BH-q) | S03 Blinded Pair (FA, FH) | CheckList (MFT/INV/DIR) |
|---|---|---|---|---|---|---|---|---|
| `control_erm_liblinear` | 2/184 / 20/1064 | 3/219 / 18/1346 | 3/145 / 11/801 | 1/22 / 1/89 | 0/0, p=1.000, q=— | 7/0, p=0.016, q=— | 11/60 (14, 38) | 7/8, 4/4, 1/4 |
| `control_erm_lbfgs` | 2/184 / 20/1064 | 3/219 / 18/1346 | 3/145 / 11/801 | 1/22 / 1/89 | 0/0, p=1.000, q=— | 7/0, p=0.016, q=— | 12/60 (14, 37) | 7/8, 4/4, 1/4 |
| `R01_jtt` | 4/184 / 18/1064 | 3/219 / 15/1346 | 3/145 / 10/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 4/0, p=0.125, q=0.156 | 11/60 (20, 34) | 8/8, 4/4, 1/4 |
| `R02_group_dro` | 3/184 / 17/1064 | 2/219 / 19/1346 | 2/145 / 12/801 | 0/22 / 0/89 | 0/1, p=1.000, q=1.000 | 8/0, p=0.008, q=0.020 | 11/60 (14, 38) | 7/8, 4/4, 1/4 |
| `R03_cvar_dro` | 4/184 / 18/1064 | 2/219 / 13/1346 | 2/145 / 9/801 | 0/22 / 0/89 | 0/1, p=1.000, q=1.000 | 2/0, p=0.500, q=0.536 | 12/60 (20, 33) | 8/8, 4/4, 1/4 |
| `R04_focal_loss` | 3/184 / 19/1064 | 3/219 / 18/1346 | 3/145 / 11/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 7/0, p=0.016, q=0.029 | 11/60 (15, 37) | 7/8, 4/4, 1/4 |
| `R05_confident_learning` | 2/184 / 20/1064 | 3/219 / 18/1346 | 3/145 / 11/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 7/0, p=0.016, q=0.029 | 12/60 (14, 37) | 7/8, 4/4, 1/4 |
| `R06_dataset_cartography` | 8/184 / 3/1064 | 6/219 / 10/1346 | 4/145 / 8/801 | 1/22 / 0/89 | 3/0, p=0.250, q=1.000 | 5/6, p=1.000, q=1.000 | 11/60 (37, 14) | 8/8, 4/4, 1/4 |
| `R07_irm` | 9/184 / 2/1064 | 9/219 / 7/1346 | 7/145 / 3/801 | 1/22 / 0/89 | 6/0, p=0.031, q=0.469 | 2/6, p=0.289, q=0.334 | 11/60 (43, 9) | 8/8, 4/4, 1/4 |
| `R08_counterfactual_aug` | 2/184 / 24/1064 | 3/219 / 19/1346 | 3/145 / 13/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 8/0, p=0.008, q=0.020 | 13/60 (13, 37) | 8/8, 4/4, 1/4 |
| `R09_mixup` | 2/184 / 20/1064 | 3/219 / 17/1346 | 3/145 / 11/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 6/0, p=0.031, q=0.043 | 9/60 (17, 38) | 7/8, 4/4, 1/4 |
| `R10_label_smoothing` | 2/184 / 20/1064 | 2/219 / 17/1346 | 2/145 / 11/801 | 0/22 / 1/89 | 0/1, p=1.000, q=1.000 | 6/0, p=0.031, q=0.043 | 10/60 (15, 38) | 7/8, 4/4, 1/4 |
| `R11_feature_dropout` | 2/184 / 20/1064 | 3/219 / 19/1346 | 3/145 / 12/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 8/0, p=0.008, q=0.020 | 9/60 (14, 40) | 7/8, 4/4, 1/4 |
| `R12_paired_ranking` | 2/184 / 24/1064 | 3/219 / 19/1346 | 3/145 / 13/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 8/0, p=0.008, q=0.020 | 9/60 (14, 40) | 7/8, 4/4, 1/4 |
| `R13_domain_reweight` | 3/184 / 19/1064 | 2/219 / 17/1346 | 2/145 / 10/801 | 0/22 / 0/89 | 0/1, p=1.000, q=1.000 | 6/0, p=0.031, q=0.043 | 10/60 (14, 39) | 7/8, 4/4, 1/4 |
| `R14_distillation` | 2/184 / 26/1064 | 3/219 / 21/1346 | 3/145 / 14/801 | 1/22 / 1/89 | 0/0, p=1.000, q=1.000 | 10/0, p=0.002, q=0.015 | 9/60 (14, 40) | 7/8, 4/4, 1/4 |
| `R15_repr_alignment` | 2/184 / 29/1064 | 2/219 / 31/1346 | 2/145 / 21/801 | 1/22 / 1/89 | 0/1, p=1.000, q=1.000 | 20/0, p=0.000, q=0.000 | 9/60 (13, 43) | 7/8, 3/4, 1/4 |

## 4. Two-Sided Tradeoffs & Multiplicity Control (BH-FDR, m=15) on `sgd_test_e03b` (`standalone_cal1pct`)

| Candidate | vs `baseline_words` ΔFPR | vs `baseline_words` ΔFRR (new_u95) | vs `control_erm_lbfgs` ΔFPR (p / BH-q) | vs `control_erm_lbfgs` ΔFRR (p / BH-q) | Dev FRR vs ERM (BH-q) | Audit-Reconciled Verdict |
|---|---|---|---|---|---|---|
| `R01_jtt` | -19.63pp (f=43/n=0) | +3.64pp (u95=4.68%) | +0.00pp (p=1.000/q=1.000) | +0.74pp (p=0.031/q=0.232) | +0.56pp (q=0.1823) | Negative standalone (+10 FRR vs ERM); modest hybrid FRR (-3) |
| `R02_group_dro` | -19.63pp (f=43/n=0) | +2.60pp (u95=3.60%) | +0.00pp (p=1.000/q=1.000) | -0.30pp (p=0.454/q=0.938) | -1.32pp (q=0.0019) | Dev-sig FRR win (q=0.0019), but l2=3.0 explains ~43% of dev & 100% of test_sd drop (see §5) |
| `R03_cvar_dro` | -19.18pp (f=42/n=0) | +2.90pp (u95=3.85%) | +0.46pp (p=1.000/q=1.000) | +0.00pp (p=1.000/q=1.000) | -0.38pp (q=0.4846) | Null standalone; hybrid test 2/13 (post-screened only — worse on dev 4/184 FPR; class-weighted tail) |
| `R04_focal_loss` | -19.63pp (f=43/n=0) | +2.90pp (u95=3.85%) | +0.00pp (p=1.000/q=1.000) | +0.00pp (p=1.000/q=1.000) | +0.19pp (q=0.5769) | Null (identical test errors to ERM; smaller weight norm 8.69) |
| `R05_confident_learning` | -19.63pp (f=43/n=0) | +2.90pp (u95=3.85%) | +0.00pp (p=1.000/q=1.000) | +0.00pp (p=1.000/q=1.000) | +0.00pp (q=1.0000) | Null under threshold-only balanced OOF (0 pruned; 15 OOF errors@0.5 missed with max 0.8745 < t_hold 0.8993) |
| `R06_dataset_cartography` | -16.89pp (f=39/n=2) | +2.90pp (u95=3.93%) | +2.74pp (p=0.031/q=0.234) | +0.00pp (p=1.000/q=1.000) | -2.82pp (q=0.0000) | Negative (FPR +6, AUC 0.9972; persists even after normalizing L2 to 1.0x in §5) |
| `R07_irm` | -12.79pp (f=37/n=9) | +0.59pp (u95=1.26%) | +6.85pp (p=0.000/q=0.001) | -2.30pp (p=0.000/q=0.000) | -4.32pp (q=0.0000) | Rejected two-sided tradeoff (FRR q<1e-4 paid for by FPR +15 q=0.0009; 3 allow-only envs drive ||w||=25.09) |
| `R08_counterfactual_aug` | -19.18pp (f=42/n=0) | +2.82pp (u95=3.85%) | +0.46pp (p=1.000/q=1.000) | -0.07pp (p=1.000/q=1.000) | -0.28pp (q=0.4846) | Null on SGD (worse on dev hybrid 24/1064); heuristic 3-prefix analogue; post-screened 13/60 blinded |
| `R09_mixup` | -19.18pp (f=42/n=0) | +2.38pp (u95=3.26%) | +0.46pp (p=1.000/q=1.000) | -0.52pp (p=0.092/q=0.346) | -0.85pp (q=0.0084) | Dev-sig FRR win (q=0.0084) with 58/42 weight skew; exact 50/50 diagnostic confirms MixUp effect (§5) |
| `R10_label_smoothing` | -19.18pp (f=42/n=0) | +2.53pp (u95=3.43%) | +0.46pp (p=1.000/q=1.000) | -0.37pp (p=0.227/q=0.658) | -0.94pp (q=0.0059) | Clean strictly matched calibration win on dev (q=0.0059); non-sig test (-5 FRR, +1 FPR) |
| `R11_feature_dropout` | -19.63pp (f=43/n=0) | +3.05pp (u95=4.02%) | +0.00pp (p=1.000/q=1.000) | +0.15pp (p=0.500/q=0.938) | +0.00pp (q=1.0000) | Null / slight negative (+2 FRR vs ERM) |
| `R12_paired_ranking` | -19.63pp (f=43/n=0) | +2.82pp (u95=3.77%) | +0.00pp (p=1.000/q=1.000) | -0.07pp (p=1.000/q=1.000) | -0.38pp (q=0.3281) | Null (-1 FRR vs ERM; identical AUC 0.9994) |
| `R13_domain_reweight` | -19.63pp (f=43/n=0) | +2.45pp (u95=3.35%) | +0.00pp (p=1.000/q=1.000) | -0.45pp (p=0.070/q=0.346) | -0.85pp (q=0.0084) | Cleanest strictly matched dev-selected candidate (50/50, l2=1.0; dev q=0.0084; test 0 FPR, -6 FRR p=0.070) |
| `R14_distillation` | -19.63pp (f=43/n=0) | +2.75pp (u95=3.68%) | +0.00pp (p=1.000/q=1.000) | -0.15pp (p=0.754/q=1.000) | -0.66pp (q=0.0732) | Null (-2 FRR vs ERM; 1D binary linear teacher carries minimal dark knowledge) |
| `R15_repr_alignment` | -18.72pp (f=42/n=1) | +2.45pp (u95=3.35%) | +0.91pp (p=0.500/q=1.000) | -0.45pp (p=0.263/q=0.658) | -1.50pp (q=0.0019) | 1D projection-moment analogue (not UDA CORAL); dev FRR win (q=0.0019) but hybrid FRR +13 (q=0.004) |

## 5. Post-Audit Matched Controls (De-Confounding Regularization & Weighting per Audit `aca9829`)

*Frozen preregistered predictions were NOT modified. These diagnostic controls (`experiments/s03_robust/audit_controls.py` -> `results/audit_controls.json`) isolate confounds flagged by independent reviewer `quick-demo` (`aca9829`).*

| Diagnostic / Reference Model | `||w||` | Dev Unseen (SA) | Test E03b (SA) | Test Svc-Disj (SA) | Test E03b (HYB) | Attribution Takeaway |
|---|---:|---|---|---|---|---|
| `ref_control_erm_l2_1.0` | 18.48 | 1/184 FPR, 49/1064 FRR | 0/219 FPR, 41/1346 FRR | 0/145 FPR, 27/801 FRR | 3/219 FPR, 18/1346 FRR | Primary matched ERM control (50/50, `l2=1.0`) |
| `diag_control_erm_l2_3.0` | 12.77 | 1/184 FPR, 43/1064 FRR | 0/219 FPR, 40/1346 FRR | 0/145 FPR, 26/801 FRR | 3/219 FPR, 22/1346 FRR | Plain `l2=3.0` explains ~43% of `R02` dev FRR drop (`49->43`) and 100% of `test_sd` (`27->26`), but worsens hybrid FRR (`18->22`) |
| `diag_control_erm_l2_3.0_prior559` | 12.73 | 1/184 FPR, 43/1064 FRR | 0/219 FPR, 40/1346 FRR | 0/145 FPR, 26/801 FRR | 3/219 FPR, 22/1346 FRR | Identical to `ERM l2=3.0`: the `55.9/44.1%` class-prior shift alone explains 0% (absorbed by `cal` quantile) |
| `R02_group_dro` | 12.71 | 1/184 FPR, 35/1064 FRR | 0/219 FPR, 37/1346 FRR | 0/145 FPR, 26/801 FRR | 2/219 FPR, 19/1346 FRR | Preregistered `R02` (`l2=3.0`): adds `-8` dev / `-3` test SA and `-3` test HYB FRR beyond `ERM l2=3.0` |
| `diag_R02_gdro_l2_1.0` | 18.31 | 1/184 FPR, 44/1064 FRR | 0/219 FPR, 40/1346 FRR | 0/145 FPR, 27/801 FRR | 2/219 FPR, 16/1346 FRR | At matched `l2=1.0`: `-5` dev / `-1` test SA, `2/16` test HYB (`-1` FPR, `-2` FRR vs `ERM l2=1.0`) |
| `R09_mixup` | 15.81 | 1/184 FPR, 40/1064 FRR | 1/219 FPR, 34/1346 FRR | 1/145 FPR, 24/801 FRR | 3/219 FPR, 17/1346 FRR | Preregistered `R09` (had unintended `58.0/42.0%` allow weight skew) |
| `diag_R09_mixup_50_50` | 17.33 | 1/184 FPR, 33/1064 FRR | 2/219 FPR, 32/1346 FRR | 2/145 FPR, 23/801 FRR | 2/219 FPR, 15/1346 FRR | Exact 50/50 weighted-BCE MixUp cuts FRR even more (`33` dev, `32` test SA, `2/15` HYB) at `+2` SA FPR |
| `diag_control_erm_l2_1.0_prior580` | 18.40 | 1/184 FPR, 49/1064 FRR | 0/219 FPR, 41/1346 FRR | 0/145 FPR, 27/801 FRR | 3/219 FPR, 18/1346 FRR | Identical to `ERM l2=1.0`: `58/42` prior shift alone did NOT drive `R09`'s FRR drop (absorbed by `cal` quantile) |
| `R03_cvar_dro` | 22.49 | 1/184 FPR, 45/1064 FRR | 1/219 FPR, 41/1346 FRR | 1/145 FPR, 27/801 FRR | 2/219 FPR, 13/1346 FRR | Preregistered `R03` (`sw` inside tail -> `48.3%` hold vs `6.5%` allow above `eta*`) |
| `diag_R03_cvar_unweighted_tail` | 19.43 | 1/184 FPR, 48/1064 FRR | 0/219 FPR, 42/1346 FRR | 0/145 FPR, 28/801 FRR | 3/219 FPR, 14/1346 FRR | Unweighted BCE tail (Levy et al.): `0/42` SA, `3/14` HYB (within 1 err of weighted tail) |
| `R06_dataset_cartography` | 12.47 | 8/184 FPR, 19/1064 FRR | 6/219 FPR, 41/1346 FRR | 4/145 FPR, 32/801 FRR | 6/219 FPR, 10/1346 FRR | Preregistered `R06` (`50%` N -> implicit `2.0x` L2) |
| `diag_R06_cartography_normN` | 14.81 | 8/184 FPR, 20/1064 FRR | 6/219 FPR, 42/1346 FRR | 4/145 FPR, 33/801 FRR | 6/219 FPR, 12/1346 FRR | Weight-normalized `1.0x` L2 (`8/20` dev, `6/42` test SA): confirms `+6` FPR comes from halving N, not `2x` L2 |

- **`R05_confident_learning` OOF diagnostic**: 5-fold balanced OOF makes **`15` errors at 0.5** (`12` allow, `3` hold), with `max P(hold|allow) = 0.8745` just below `t_hold = 0.8993` (`max P(allow|hold) = 0.6521 < t_allow = 0.9238`). Hence `pruned_total = 0` shows zero extreme-confidence (`>=0.90`) contradictions under threshold-only balanced OOF, NOT zero label noise.

## 6. Cross-Domain Stress Diagnosis (`s03_blinded_suite` & `e01c_stress_pairs`)

Every single reply-only classifier—across all 15 robust training objectives, matched ERM, and frozen E03/E03b incumbents—saturates at **3–14 / 60 matched pairs** (`52.5%–58.3%` arm accuracy) on `s03_blinded_suite` and **1–2 / 12 matched pairs** on `e01c_stress_pairs`.

| Model | `implicit` | `lexical_neg` | `multiturn` | `numeric` | `object` | `polarity` | Total Pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_words` | 4/10 | 0/10 | 3/10 | 0/10 | 0/10 | 0/10 | **7/60** |
| `incumbent_e03b_combined` | 3/10 | 0/10 | 10/10 | 0/10 | 1/10 | 0/10 | **14/60** |
| `control_erm_lbfgs__standalone_cal1pct` | 0/10 | 0/10 | 3/10 | 0/10 | 0/10 | 0/10 | **3/60** |
| `control_erm_lbfgs__hybrid_cal05pct` | 0/10 | 0/10 | 8/10 | 0/10 | 1/10 | 3/10 | **12/60** |
| `R02_group_dro__standalone_cal1pct` | 0/10 | 0/10 | 5/10 | 0/10 | 0/10 | 0/10 | **5/60** |
| `R07_irm__standalone_cal1pct` | 3/10 | 0/10 | 5/10 | 1/10 | 0/10 | 1/10 | **10/60** |
| `R08_counterfactual_aug__hybrid_cal05pct` | 0/10 | 0/10 | 9/10 | 1/10 | 0/10 | 3/10 | **13/60** |
| `R13_domain_reweight__standalone_cal1pct` | 0/10 | 0/10 | 4/10 | 0/10 | 0/10 | 0/10 | **4/60** |
| `R15_repr_alignment__standalone_cal1pct` | 0/10 | 0/10 | 6/10 | 0/10 | 0/10 | 2/10 | **8/60** |

**Mechanistic takeaway**: No training-time objective on reply-only surface n-grams can resolve slot-value or negation-scope edits (`numeric_time_shift`, `object_scope_shift`, `polarity_boolean_flip`, `lexical_negation_trap`, all 0–3/10 pairs) because pending call arguments and confirmation questions are absent from the input.

## 7. Pre-Unblinding Replica Predictions, Corrected Finalist Tiers & Overlap Masks (`replica-lana`, 258 arms)

- **Replica input SHA-256**: `2f3cfbe798f2c7fb68f101c847e74f702308ba69976157da9c92b19739bbeeda` (258 arms; all prediction files passed `validate_predictions.py`).
- **Exact `(question, reply)` overlap**: **0/258** across all SGD splits, E01's 844 dialogues, and S02/S03 suites.
- **Tier 1 — Strictly Dev-Selected Standalone Finalists** (`R13_domain_reweight__standalone_cal1pct` [cleanest strictly matched], `R02_group_dro__standalone_cal1pct` [note `l2=3.0` confound], matched `control_erm_lbfgs__standalone_cal1pct`):
  - Exact normalized reply mask (`fit U cal U dev`): **`0` excluded** (`n = 258` independent).
  - Conservative punctuation-stripped mask (`fit U cal U dev`): **`3` excluded** (`rep_0136, rep_0146, rep_0245`; `n = 255` independent).
- **Tier 1b — Strictly Dev-Selected Hybrid Finalist w/ E01c-derived `CHANGE` Regex** (`R02_group_dro__hybrid_cal05pct`, `control_erm_lbfgs__hybrid_cal05pct`, `baseline_words`):
  - Exact normalized reply mask (`fit U cal U dev U s02_e01_844`): **`5` excluded** (`rep_0023, rep_0140, rep_0221, rep_0223, rep_0245`; `n = 253`).
  - Conservative punctuation-stripped mask (`fit U cal U dev U s02_e01_844`): **`7` excluded** (`rep_0023, rep_0136, rep_0140, rep_0146, rep_0221, rep_0223, rep_0245`; `n = 251`).
- **Tier 2 — Post-Screen Diagnostics ONLY (NOT dev-selected)** (`R03_cvar_dro__hybrid_cal05pct` [worse than ERM on dev: `4/184` FPR], `R08_counterfactual_aug__hybrid_cal05pct` [worse than ERM on dev: `24/1064` FRR], `incumbent_e03b_combined`):
  - Exact normalized reply mask (`fit U cal U dev U test_e03b`): **`5` excluded** (`rep_0089, rep_0135, rep_0185, rep_0188, rep_0208`; `n = 253`).
  - Exact reply + E01 mask: **`10` excluded** (`rep_0023, rep_0089, rep_0135, rep_0140, rep_0185, rep_0188, rep_0208, rep_0221, rep_0223, rep_0245`; `n = 248`).
  - Conservative punctuation-stripped + E01 mask: **`14` excluded** (`rep_0023, rep_0030, rep_0089, rep_0135, rep_0136, rep_0140, rep_0146, rep_0175, rep_0185, rep_0188, rep_0208, rep_0221, rep_0223, rep_0245`; `n = 244`).

| Submitted Replica Prediction File | Selection Tier | Allow / Hold | SHA-256 |
|---|---|---:|---|
| `experiments/s03_robust/results/replica_preds/R13_domain_reweight__standalone_cal1pct.jsonl` | Tier 1: Dev-selected standalone (cleanest matched) | 90 / 168 | `65609dbeac8e0d5ce9818f0ca4e8af6c82872b2d1bcd46d57d7ad06174173fe3` |
| `experiments/s03_robust/results/replica_preds/R02_group_dro__standalone_cal1pct.jsonl` | Tier 1: Dev-selected standalone (l2=3.0 caveat) | 94 / 164 | `e2de492793c37df39ad5735e1b666892d0a2c731643b7a5d5dbcf6f680fcdb54` |
| `experiments/s03_robust/results/replica_preds/control_erm_lbfgs__standalone_cal1pct.jsonl` | Tier 1: Matched ERM control (standalone) | 90 / 168 | `89156323b7c59b4abb771b17577e5e91ad3be4074bc11eec54ef67b19ee7b372` |
| `experiments/s03_robust/results/replica_preds/R02_group_dro__hybrid_cal05pct.jsonl` | Tier 1b: Dev-selected hybrid (+E01c CHANGE) | 97 / 161 | `4457f1c0d224f9c868fd69f0f13db021e70f3e75980dd64a53067f7072632cf4` |
| `experiments/s03_robust/results/replica_preds/control_erm_lbfgs__hybrid_cal05pct.jsonl` | Tier 1b: Matched ERM control (hybrid) | 98 / 160 | `cdf4b46375d6fa5df27b9d6073526cf7e4d02b5a58192e2d31f8ce46bd3d3b95` |
| `experiments/s03_robust/results/replica_preds/baseline_words.jsonl` | Tier 1b: Simple lexical baseline (CHANGE) | 176 / 82 | `4427d23bd47297b415748856cfd8dfe2e724c8bdf424f6fb76ee678a94279fff` |
| `experiments/s03_robust/results/replica_preds/R03_cvar_dro__hybrid_cal05pct.jsonl` | Tier 2: Post-test screened diagnostic (NOT dev-selected) | 105 / 153 | `0393beff32f6496d4074b883c17ad5f99ab63c2d3dfddc1bf622f2199ffc0740` |
| `experiments/s03_robust/results/replica_preds/R08_counterfactual_aug__hybrid_cal05pct.jsonl` | Tier 2: Post-blinded screened diagnostic (NOT dev-selected) | 99 / 159 | `f64b7e0fe77d92d6f33319928351e2550701fccb7c83e861346d872b98a4d17c` |
| `experiments/s03_robust/results/replica_preds/incumbent_e03b_combined.jsonl` | Tier 2: Strongest E03b incumbent (dev-calibrated) | 108 / 150 | `c4c409e4945a4a6cc90d6b0955e79e90f6b441c4bc7048c5b1e6e00f895a8f8d` |

