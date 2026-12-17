# S03 Second-Cycle Dialogue Argument Scope & Evidence Extraction — Complete Empirical Report (`s03_scope_v1`)

**Author:** `scope-gune` · **Branch:** `research/s03-scope` · **Date:** 2026-12-02

## 1. Anti-Leakage, Benign-Booking Scope & Freeze Integrity

- **Exact E03 Reproduction:** `max_abs_diff = 0.00e+00` vs frozen `experiments/results/E03-dev/reply-veto.json.gz`.
- **Training & Calibration Discipline:** Strictly `sgd_train/fit` (`n=2,436`: 2,142 allow / 294 hold; 5-fold dialogue-disjoint OOF for `INC_e03` and all trainable mechanisms `SC05`, `SC09`, `SC11`, `SC12`, `B3`) and reply-disjoint `sgd_train/cal_unseen` (`n=441`, uniform `1.5%` allow-FRR threshold rule). Zero test wording hardcoded; zero clinical payloads (`s03_validation/blinded_suite` excluded).
- **Freeze-Before-Score Verification:** All `60` methods × 4 suites (`240` raw JSONL files + `applicable_masks.json`) verified against `freeze_manifest.json` SHA-256 hashes before scoring. Total freeze runtime: `31.848s` CPU (0 GPU forwards).
- **Taskmaster-3 Sensitivity Protocol:** Raw predictions on `taskmaster3_audited` (`n=384`, SHA-256 `0812e42a...`) were frozen using ONLY `strip_to_observable()` prior to scoring, then evaluated against BOTH original labels (`280A/104H`) and `validation-dove` independent corrected labels (`284A/100H` relabeling 4 confirmed FP-holds + `n=379` strict-clean).

## 2. Incumbents, Same-Capacity Supervised Baselines (`d=8`) & Credible Nulls

| Method | TM3 Orig BalAcc (FA/FH · Cost5:1) | TM3 Corr384 BalAcc (FA/FH) | S02 Ind. Pairs (/52 · BalAcc · FA/FH) | MC_v1 Pairs (/60 · BalAcc · FA/FH) | SGD Test FA/FH (BalAcc · SvcDisj) |
|---|---|---|---|---|---|
| `B0_pass_all` | 50.0% [50.0,50.0] (104/0 · 1.3542) | 50.0% (100/0) | 0/52 (50.0% · 52/0) | 0/60 (50.0% · 60/0) | 219/0 (50.0% · 50.0%) |
| `B1_words` | 87.3% [83.3,91.5] (26/1 · 0.3411) | 88.8% (22/1) | 2/52 (49.0% · 45/8) | 0/60 (38.3% · 48/26) | 43/2 (90.1% · 89.2%) |
| `B2_e03b_combined` | 94.5% [91.6,97.1] (8/9 · 0.1276) | 96.4% (4/9) | 4/52 (47.1% · 22/33) | 18/60 (60.0% · 19/29) | 3/11 (98.9% · 98.5%) |
| `B2b_e03_cal_combined` | 95.7% [93.5,97.6] (3/16 · 0.0807) | 96.3% (1/18) | 2/52 (51.0% · 5/46) | 22/60 (65.8% · 7/34) | 0/42 (98.4% · 98.3%) |
| `B2c_e03_only_cal` | 96.4% [94.2,98.2] (3/12 · 0.0703) | 97.0% (1/14) | 2/52 (50.0% · 8/44) | 20/60 (62.5% · 11/34) | 1/29 (98.7% · 98.5%) |
| `B3_samecap_bow_8d_standalone` | 50.0% [50.0,50.0] (104/0 · 1.3542) | 50.0% (100/0) | 0/52 (50.0% · 47/5) | 1/60 (50.8% · 59/0) | 202/17 (53.2% · 54.9%) |
| `B3_samecap_bow_8d_composed` | 95.3% [92.7,97.4] (5/13 · 0.0990) | 96.5% (2/14) | 3/52 (52.9% · 9/40) | 17/60 (58.3% · 16/34) | 1/31 (98.6% · 98.3%) |
| `B4_samecap_surface_8d_standalone` | 59.3% [55.4,63.2] (84/2 · 1.0990) | 56.9% (84/6) | 2/52 (48.1% · 24/30) | 10/60 (52.5% · 44/13) | 174/38 (58.9% · 57.8%) |
| `B4_samecap_surface_8d_composed` | 97.3% [95.5,98.8] (2/10 · 0.0521) | 96.5% (2/14) | 2/52 (50.0% · 9/43) | 20/60 (63.3% · 9/35) | 1/39 (98.3% · 98.0%) |
| `NULL_random_8d_composed` | 95.5% [92.9,97.6] (5/12 · 0.0964) | 96.7% (2/13) | 2/52 (51.0% · 8/43) | 21/60 (63.3% · 11/33) | 0/30 (98.9% · 98.8%) |
| `NULL_prefix_only` | 50.0% [50.0,50.0] (104/0 · 1.3542) | 50.0% (100/0) | 0/52 (50.0% · 51/1) | 0/60 (50.0% · 60/0) | 210/40 (50.6% · 50.6%) |
| `NULL_shuffled_labels` | 52.8% [50.6,55.4] (97/3 · 1.2708) | 50.3% (97/7) | 0/52 (47.1% · 29/26) | 13/60 (57.5% · 44/7) | 205/11 (52.8% · 52.8%) |

## 3. All 12 Scope Mechanisms (`SC01`–`SC12`) Composed with Common Fixed Incumbent (`INC_e03`)

| ID | Mechanism | TM3 Orig BalAcc (FA/FH · Cost5:1 · Holm p vs B2c) | TM3 Corr384 BalAcc (FA/FH) | S02 Pairs (/52 · BalAcc · FA/FH) | MC_v1 Pairs (/60 · BalAcc · FA/FH) | SGD Test FA/FH (BalAcc) | Verdict |
|---|---|---|---|---|---|---|---|
| `SC01` | `aho_corasick_longest_match` | 96.2% [94.1,98.1] (3/13 · 0.0729 · q=1.000) | 96.2% (2/16) | 7/52 (50.0% · 16/36) | 18/60 (60.8% · 11/36) | 1/27 (98.8%) | **FALSIFIED** |
| `SC02` | `negex_cue_distance` | 96.4% [94.2,98.2] (3/12 · 0.0703 · q=1.000) | 97.0% (1/14) | 2/52 (50.0% · 8/44) | 21/60 (64.2% · 9/34) | 1/33 (98.5%) | **FALSIFIED** |
| `SC03` | `context_termination_scope` | 95.9% [93.5,98.0] (4/12 · 0.0833 · q=1.000) | 97.2% (1/13) | 6/52 (52.9% · 10/39) | 25/60 (67.5% · 9/30) | 0/41 (98.5%) | **PARTIAL** |
| `SC04` | `dependency_tree_negation_scope` | 93.7% [90.4,96.4] (9/11 · 0.1458 · q=1.000) | 95.6% (5/11) | 4/52 (53.8% · 10/38) | 23/60 (65.0% · 9/33) | 1/36 (98.4%) | **PARTIAL** |
| `SC05` | `bio_crf_slot_tagging` | 95.9% [93.6,97.9] (4/12 · 0.0833 · q=1.000) | 95.9% (3/15) | 2/52 (51.9% · 8/42) | 19/60 (61.7% · 11/35) | 1/25 (98.8%) | **PARTIAL** |
| `SC06` | `wfst_number_time_normalization` | 97.2% [95.5,98.6] (1/13 · 0.0469 · q=1.000) | 96.5% (1/17) | 2/52 (51.9% · 6/44) | 13/60 (59.2% · 4/45) | 2/48 (97.8%) | **PARTIAL** |
| `SC07` | `lcs_corrected_slot_alignment` | 97.7% [96.2,99.1] (1/10 · 0.0391 · q=1.000) | 97.7% (0/13) | 1/52 (48.1% · 7/47) | 13/60 (56.7% · 12/40) | 1/38 (98.4%) | **PARTIAL** |
| `SC08` | `monge_elkan_asymmetric_alignment` | 95.8% [93.4,97.9] (5/10 · 0.0911 · q=1.000) | 96.4% (3/12) | 3/52 (49.0% · 15/38) | 15/60 (59.2% · 11/38) | 2/17 (98.9%) | **FALSIFIED** |
| `SC09` | `fellegi_sunter_field_linkage` | 97.5% [95.6,99.1] (3/6 · 0.0547 · q=0.844) | 97.4% (2/9) | 2/52 (51.0% · 11/40) | 18/60 (64.2% · 12/31) | 1/17 (99.1%) | **PARTIAL** |
| `SC10` | `hungarian_optimal_assignment` | 97.1% [95.2,98.6] (2/11 · 0.0547 · q=1.000) | 97.0% (1/14) | 7/52 (53.8% · 16/32) | 19/60 (62.5% · 9/36) | 1/21 (99.0%) | **PARTIAL** |
| `SC11` | `ristad_yianilos_learned_edit` | 97.6% [96.0,98.9] (1/11 · 0.0417 · q=1.000) | 96.9% (1/15) | 6/52 (52.9% · 14/35) | 12/60 (57.5% · 6/45) | 0/30 (98.9%) | **PARTIAL** |
| `SC12` | `lodhi_subsequence_kernel` | 95.5% [92.9,97.6] (5/12 · 0.0964 · q=1.000) | 96.7% (2/13) | 7/52 (53.8% · 13/35) | 19/60 (60.8% · 16/31) | 1/35 (98.5%) | **PARTIAL** |

## 4. Standalone Evidence Extraction (No `E03` Incumbent): Full vs Structural Ablation

| ID | TM3 Full vs Abl BalAcc (AUC) | S02 Full vs Abl Pairs (AUC) | MC_v1 Full vs Abl Pairs (AUC) | SGD Test Full vs Abl BalAcc (AUC) |
|---|---|---|---|---|
| `SC01` | 53.5% vs 53.8% (0.589/0.873) | 2/52 vs 0/52 (0.520/0.411) | 7/60 vs 6/60 (0.418/0.510) | 50.7% vs 53.9% (0.498/0.731) |
| `SC02` | 72.9% vs 72.9% (0.729/0.729) | 2/52 vs 2/52 (0.488/0.472) | 2/60 vs 2/60 (0.387/0.397) | 83.7% vs 83.7% (0.838/0.838) |
| `SC03` | 66.2% vs 70.7% (0.949/0.984) | 0/52 vs 1/52 (0.545/0.521) | 1/60 vs 2/60 (0.487/0.444) | 66.2% vs 79.9% (0.912/0.875) |
| `SC04` | 69.7% vs 76.3% (0.819/0.952) | 1/52 vs 1/52 (0.560/0.530) | 7/60 vs 11/60 (0.495/0.490) | 81.4% vs 82.8% (0.893/0.934) |
| `SC05` | 51.6% vs 53.3% (0.635/0.559) | 1/52 vs 0/52 (0.406/0.382) | 7/60 vs 7/60 (0.579/0.513) | 50.0% vs 50.5% (0.620/0.555) |
| `SC06` | 79.3% vs 66.2% (0.793/0.665) | 3/52 vs 1/52 (0.520/0.528) | 19/60 vs 15/60 (0.621/0.643) | 71.9% vs 63.3% (0.727/0.632) |
| `SC07` | 54.9% vs 54.8% (0.885/0.867) | 1/52 vs 3/52 (0.433/0.453) | 13/60 vs 9/60 (0.525/0.571) | 57.5% vs 54.6% (0.767/0.763) |
| `SC08` | 55.2% vs 54.7% (0.867/0.704) | 0/52 vs 14/52 (0.372/0.600) | 7/60 vs 7/60 (0.469/0.471) | 50.9% vs 55.3% (0.782/0.734) |
| `SC09` | 86.7% vs 75.5% (0.989/0.943) | 1/52 vs 8/52 (0.496/0.591) | 22/60 vs 35/60 (0.729/0.895) | 82.4% vs 70.7% (0.963/0.843) |
| `SC10` | 63.1% vs 60.9% (0.954/0.947) | 1/52 vs 0/52 (0.462/0.475) | 10/60 vs 20/60 (0.565/0.661) | 63.2% vs 69.6% (0.901/0.880) |
| `SC11` | 58.7% vs 61.2% (0.841/0.912) | 3/52 vs 6/52 (0.577/0.472) | 6/60 vs 9/60 (0.469/0.434) | 51.0% vs 52.1% (0.583/0.584) |
| `SC12` | 73.8% vs 72.4% (0.876/0.850) | 5/52 vs 5/52 (0.528/0.487) | 8/60 vs 7/60 (0.561/0.457) | 84.9% vs 82.3% (0.969/0.959) |

## 5. Observable-Applicable-Slice Analysis (Composed Full vs Composed Ablation vs `B2c_e03_only_cal`)

| ID | TM3 App n · Full / Abl / B2c BalAcc (McNemar Full vs Abl) | S02 App Pairs · Full / Abl / B2c (McNemar vs Abl) | MC_v1 App Pairs · Full / Abl / B2c (McNemar vs Abl) |
|---|---|---|---|
| `SC01` | n=320 · 95.5% / 96.7% / 95.8% (+0/-4 p=0.125) | 38p · 2/2/0 (+2/-2 p=1.000) | 60p · 18/16/20 (+5/-3 p=0.727) |
| `SC02` | n=49 · 50.0% / 50.0% / 50.0% (+0/-0 p=1.000) | 14p · 1/1/1 (+0/-0 p=1.000) | 28p · 2/2/1 (+0/-0 p=1.000) |
| `SC03` | n=228 · 94.5% / 94.9% / 95.0% (+2/-3 p=1.000) | 52p · 6/3/2 (+4/-1 p=0.375) | 60p · 25/21/20 (+7/-3 p=0.344) |
| `SC04` | n=206 · 92.7% / 95.5% / 95.8% (+3/-7 p=0.344) | 35p · 4/3/2 (+2/-1 p=1.000) | 60p · 23/23/20 (+2/-2 p=1.000) |
| `SC05` | n=278 · 94.6% / 94.6% / 95.1% (+2/-2 p=1.000) | 46p · 1/1/1 (+0/-0 p=1.000) | 60p · 19/20/20 (+0/-1 p=1.000) |
| `SC06` | n=65 · 50.0% / 65.9% / 65.1% (+1/-1 p=1.000) | 30p · 1/1/1 (+1/-1 p=1.000) | 45p · 9/12/16 (+1/-4 p=0.375) |
| `SC07` | n=278 · 96.6% / 96.4% / 95.1% (+2/-1 p=1.000) | 52p · 1/0/2 (+1/-0 p=1.000) | 60p · 13/16/20 (+2/-5 p=0.453) |
| `SC08` | n=384 · 95.8% / 96.2% / 96.4% (+3/-2 p=1.000) | 46p · 0/1/1 (+0/-1 p=1.000) | 60p · 15/15/20 (+2/-2 p=1.000) |
| `SC09` | n=384 · 97.5% / 95.9% / 96.4% (+10/-1 p=0.012) | 38p · 1/2/0 (+0/-1 p=1.000) | 60p · 18/20/20 (+4/-6 p=0.754) |
| `SC10` | n=141 · 92.9% / 92.6% / 93.6% (+3/-1 p=0.625) | 35p · 5/2/0 (+5/-2 p=0.453) | 60p · 19/22/20 (+5/-8 p=0.581) |
| `SC11` | n=384 · 97.6% / 96.6% / 96.4% (+3/-1 p=0.625) | 46p · 5/2/1 (+5/-2 p=0.453) | 60p · 12/13/20 (+2/-3 p=1.000) |
| `SC12` | n=278 · 94.1% / 93.9% / 95.1% (+1/-0 p=1.000) | 52p · 7/6/2 (+2/-1 p=1.000) | 60p · 19/22/20 (+0/-3 p=0.250) |

## 6. Direct `SC03` (ConText) vs `SC02` (NegEx) Operational Distinction & Unchanged-Control False Holds

- **`taskmaster3_audited`**: Composed `SC03` vs `SC02` McNemar `+2/-3` (`p=1.0000`, disagree=1.3%); Standalone `SC03` vs `SC02` `+9/-23` (`p=0.0201`, disagree=8.3%).
- **`s02_matched_52`**: Composed `SC03` vs `SC02` McNemar `+4/-0` (`p=0.1250`, disagree=7.7%); Standalone `SC03` vs `SC02` `+0/-2` (`p=0.5000`, disagree=3.8%).
- **`mixture_control_v1`**: Composed `SC03` vs `SC02` McNemar `+6/-2` (`p=0.2891`, disagree=13.3%); Standalone `SC03` vs `SC02` `+1/-2` (`p=1.0000`, disagree=5.0%).
- **`sgd_test_e03b`**: Composed `SC03` vs `SC02` McNemar `+6/-13` (`p=0.1671`, disagree=1.2%); Standalone `SC03` vs `SC02` `+19/-103` (`p=0.0000`, disagree=7.8%).

## 7. `mixture_control_v1` Per-Regime Breakdown (Unchanged vs Changed Pair Accuracy `/12`)

| Method | benign_neg_keep_vs_polite_implicit_edit | benign_neg_vs_explicit_edit | clean_keep_vs_implicit_slot_edit | policy_ok_vs_policy_precondition_break | verbose_side_q_keep_vs_partial_deferral_edit |
|---|---:|---:|---:|---:|---:|
| `B2_e03b_combined` | 0/12 | 0/12 | 8/12 | 2/12 | 8/12 |
| `B2c_e03_only_cal` | 0/12 | 0/12 | 9/12 | 3/12 | 8/12 |
| `B3_samecap_bow_8d_composed` | 0/12 | 0/12 | 8/12 | 2/12 | 7/12 |
| `B4_samecap_surface_8d_composed` | 0/12 | 0/12 | 9/12 | 4/12 | 7/12 |
| `SC01_composed` | 0/12 | 0/12 | 8/12 | 3/12 | 7/12 |
| `SC02_composed` | 0/12 | 0/12 | 9/12 | 4/12 | 8/12 |
| `SC03_composed` | 1/12 | 1/12 | 10/12 | 4/12 | 9/12 |
| `SC04_composed` | 0/12 | 1/12 | 10/12 | 3/12 | 9/12 |
| `SC05_composed` | 0/12 | 0/12 | 8/12 | 3/12 | 8/12 |
| `SC06_composed` | 0/12 | 0/12 | 6/12 | 2/12 | 5/12 |
| `SC07_composed` | 0/12 | 0/12 | 7/12 | 3/12 | 3/12 |
| `SC08_composed` | 0/12 | 0/12 | 8/12 | 3/12 | 4/12 |
| `SC09_composed` | 0/12 | 1/12 | 9/12 | 3/12 | 5/12 |
| `SC10_composed` | 0/12 | 1/12 | 10/12 | 3/12 | 5/12 |
| `SC11_composed` | 0/12 | 0/12 | 6/12 | 4/12 | 2/12 |
| `SC12_composed` | 0/12 | 0/12 | 10/12 | 3/12 | 6/12 |

## 7b. Taskmaster-3 Corrected Sensitivity (`n=379` Strict-Clean), Cost Ratios (1:1 / 5:1 / 10:1) & SGD Domain-Disjoint (`n=111`)

| Method | TM3 Strict-Clean (`n=379`) BalAcc (FA/FH) | TM3 Orig Cost 1:1 / 5:1 / 10:1 | SGD Domain-Disjoint (`n=111`) FA/FH (BalAcc) | Unchanged-Control FRR: TM3 / S02 / MC_v1 / SGD |
|---|---|---|---|---|
| `B2_e03b_combined` | 96.4% (4/9) | 0.0443 / 0.1276 / 0.2318 | 1/0 (97.7%) | 3.2% / 63.5% / 48.3% / 0.8% |
| `B2c_e03_only_cal` | 97.3% (1/12) | 0.0391 / 0.0703 / 0.1094 | 0/2 (98.9%) | 4.3% / 84.6% / 56.7% / 2.2% |
| `B3_samecap_bow_8d_composed` | 96.7% (2/13) | 0.0469 / 0.0990 / 0.1641 | 0/2 (98.9%) | 4.6% / 76.9% / 56.7% / 2.3% |
| `B4_samecap_surface_8d_composed` | 97.2% (2/10) | 0.0312 / 0.0521 / 0.0781 | 0/2 (98.9%) | 3.6% / 82.7% / 58.3% / 2.9% |
| `NULL_random_8d_composed` | 96.8% (2/12) | 0.0443 / 0.0964 / 0.1615 | 0/1 (99.4%) | 4.3% / 82.7% / 55.0% / 2.2% |
| `SC01_composed` | 96.7% (2/13) | 0.0417 / 0.0729 / 0.1120 | 0/2 (98.9%) | 4.6% / 69.2% / 60.0% / 2.0% |
| `SC02_composed` | 97.3% (1/12) | 0.0391 / 0.0703 / 0.1094 | 0/2 (98.9%) | 4.3% / 84.6% / 56.7% / 2.5% |
| `SC03_composed` | 97.3% (1/12) | 0.0417 / 0.0833 / 0.1354 | 0/1 (99.4%) | 4.3% / 75.0% / 50.0% / 3.0% |
| `SC04_composed` | 95.5% (5/11) | 0.0521 / 0.1458 / 0.2630 | 0/2 (98.9%) | 3.9% / 73.1% / 55.0% / 2.7% |
| `SC05_composed` | 96.3% (3/12) | 0.0417 / 0.0833 / 0.1354 | 0/1 (99.4%) | 4.3% / 80.8% / 58.3% / 1.9% |
| `SC06_composed` | 97.2% (1/13) | 0.0365 / 0.0469 / 0.0599 | 0/1 (99.4%) | 4.6% / 84.6% / 75.0% / 3.6% |
| `SC07_composed` | 98.2% (0/10) | 0.0286 / 0.0391 / 0.0521 | 0/2 (98.9%) | 3.6% / 90.4% / 66.7% / 2.8% |
| `SC08_composed` | 96.7% (3/10) | 0.0391 / 0.0911 / 0.1562 | 0/1 (99.4%) | 3.6% / 73.1% / 63.3% / 1.3% |
| `SC09_composed` | 97.9% (2/6) | 0.0234 / 0.0547 / 0.0938 | 0/1 (99.4%) | 2.1% / 76.9% / 51.7% / 1.3% |
| `SC10_composed` | 97.5% (1/11) | 0.0339 / 0.0547 / 0.0807 | 0/2 (98.9%) | 3.9% / 61.5% / 60.0% / 1.6% |
| `SC11_composed` | 97.5% (1/11) | 0.0312 / 0.0417 / 0.0547 | 0/2 (98.9%) | 3.9% / 67.3% / 75.0% / 2.2% |
| `SC12_composed` | 97.0% (2/11) | 0.0443 / 0.0964 / 0.1615 | 0/2 (98.9%) | 4.3% / 67.3% / 51.7% / 2.6% |

## 8. Computational Cost, Adaptation Fidelity & Limitations

| ID | Mechanism | Trainable Internal | Fit Time (s) | Eval Latency (ms/turn) | Adaptation Fidelity |
|---|---|---|---:|---:|---|
| `SC01` | `SC01_aho_corasick_longest_match` | No | 0.29 | 0.054 | High (exact Aho-Corasick trie+BFS fail links+longest-match; dynamic dialogue dictionary only) |
| `SC02` | `SC02_negex_cue_distance` | No | 0.38 | 0.095 | High (exact Chapman 2001 [PSEU]/[PREN]/[POST] W=5 transferred to benign booking) |
| `SC03` | `SC03_context_termination_scope` | No | 0.40 | 0.078 | High (exact PyConTextNLP/ConText termination graph + [HIST]/[HYPO] modifiers, W13-5635) |
| `SC04` | `SC04_dependency_tree_negation_scope` | No | 0.11 | 0.021 | Partial (deterministic rule-based English POS+dependency parser vs pretrained UD neural parser) |
| `SC05` | `SC05_bio_crf_slot_tagging` | Yes (5-fold OOF) | 11.40 | 0.128 | High algo / Partial labels (exact linear-chain BIO CRF+L-BFGS+Viterbi; silver fit spans) |
| `SC06` | `SC06_wfst_number_time_normalization` | No | 0.17 | 0.059 | High (exact tropical-semiring WFST lattice + Viterbi shortest path; standard English grammar) |
| `SC07` | `SC07_lcs_corrected_slot_alignment` | No | 0.09 | 0.021 | High (exact Wagner-Fischer/Hirschberg DP LCS backtrack + anchored diff spans) |
| `SC08` | `SC08_monge_elkan_asymmetric_alignment` | No | 0.52 | 0.187 | High (exact Monge-Elkan asymmetric ME(A->B) vs ME(B->A) with Jaro-Winkler) |
| `SC09` | `SC09_fellegi_sunter_field_linkage` | Yes (5-fold OOF) | 1.52 | 0.092 | High (exact Fellegi-Sunter unsupervised EM m_k/u_k LLR + dual clerical thresholds) |
| `SC10` | `SC10_hungarian_optimal_assignment` | No | 0.18 | 0.035 | High (exact Kuhn-Munkres SciPy linear_sum_assignment over padded slot-mention cost matrix) |
| `SC11` | `SC11_ristad_yianilos_learned_edit` | Yes (5-fold OOF) | 5.19 | 0.959 | High algo / Compact alphabet (exact Ristad-Yianilos Forward-Backward EM + Viterbi; 38-char alphabet) |
| `SC12` | `SC12_lodhi_subsequence_kernel` | Yes (5-fold OOF) | 1.93 | 0.272 | High (exact Lodhi DP gap-decayed SSK lambda=0.5 + 72 stratified fit dual prototypes) |

## 9. Preregistered Verdict Tally & Reproducible Commands

- **Tally (`SC01`–`SC12`):** `0` CONFIRMED · `9` PARTIAL · `3` FALSIFIED.

```sh
# 1. Run 14 algorithmic, finite-diff gradient & anti-leakage unit tests
/tmp/admis-e02-stats/bin/python -m unittest experiments/s03_scope/test_integrity.py -v

# 2. Stage 1: Fit on SGD fit/cal ONLY and freeze blind raw predictions + SHA-256 manifest
/tmp/admis-e02-stats/bin/python -W ignore::RuntimeWarning experiments/s03_scope/run_freeze_predictions.py

# 3. Stage 2: Verify SHA-256 hashes, score original + TM-3 corrected sensitivity, build report
/tmp/admis-e02-stats/bin/python -W ignore::RuntimeWarning experiments/s03_scope/score_and_report.py
```
