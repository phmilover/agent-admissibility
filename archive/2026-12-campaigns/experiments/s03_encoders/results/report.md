# S03 Second-Cycle Encoders Track: Experimental Report (12 Paper-Grounded Relational Representations)

- **Primary seed**: `7241`; **Phase-2 replication seeds**: `[7241, 7242, 7243, 7244, 7245]`
- **Strictly `sgd_fit`-only vocab**: `2755` tokens (`min_freq=2`); **Calibration**: reply-disjoint `sgd_cal_disjoint` (`N=441`, `365 allow / 76 hold`).
- **Total local CPU wall time**: `516.87s` (GPU cost: `$0`).

## 1. Phase-1 Main Results (Seed 7241 — Standalone `cal1pct` & Threshold-Free AUROC)

| Model | Params | Train(s) | ms/t | SGD-Dev AUC | SGD-Test AUC | Test FPR/FRR (cal1%) | Test-DD AUC | TM3 AUC | TM3 FPR/FRR (cal1%) | Mix60 both (cal1/raw0) | S02-52 both (cal1/raw0) | S03-60 both (cal1/raw0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_pass_all` | 0 | 0.00 | 0.001 | 0.5000 | 0.5000 | 219/219 (100.0%) / 0/1346 (0.0%) | 0.5000 | 0.5000 | 104/104 (100.0%) / 0/280 (0.0%) | 0/60 (0/60) | 0/52 (0/52) | 0/60 (0/60) |
| `B1_change_words` | 0 | 0.00 | 0.005 | 0.9044 | 0.9011 | 43/219 (19.6%) / 2/1346 (0.1%) | 0.9545 | 0.8732 | 26/104 (25.0%) / 1/280 (0.4%) | 0/60 (0/60) | 2/52 (2/52) | 7/60 (7/60) |
| `B2_expanded_words` | 0 | 0.00 | 0.005 | 0.9360 | 0.9453 | 22/219 (10.0%) / 12/1346 (0.9%) | 0.9944 | 0.8973 | 21/104 (20.2%) / 1/280 (0.4%) | 4/60 (4/60) | 2/52 (2/52) | 6/60 (6/60) |
| `B3_e03_frozen` | 7,561 | 0.00 | 0.014 | 0.9993 | 0.9994 | 0/219 (0.0%) / 41/1346 (3.0%) | 0.9995 | 0.9905 | 3/104 (2.9%) / 16/280 (5.7%) | 23/60 (22/60) | 2/52 (3/52) | 3/60 (13/60) |
| `B4_e03b_combined` | 7,561 | 0.00 | 0.014 | 0.9993 | 0.9994 | 3/219 (1.4%) / 11/1346 (0.8%) | 0.9995 | 0.9905 | 8/104 (7.7%) / 9/280 (3.2%) | 18/60 (22/60) | 4/52 (3/52) | 14/60 (13/60) |
| `B4a_e03b_strict` | 7,561 | 0.00 | 0.014 | 0.9993 | 0.9994 | 4/219 (1.8%) / 9/1346 (0.7%) | 0.9995 | 0.9905 | 12/104 (11.5%) / 9/280 (3.2%) | 23/60 (22/60) | 4/52 (3/52) | 14/60 (13/60) |
| `B5_e03_cal_hybrid` | 7,561 | 0.00 | 0.014 | 0.9993 | 0.9994 | 3/219 (1.4%) / 11/1346 (0.8%) | 0.9995 | 0.9905 | 8/104 (7.7%) / 7/280 (2.5%) | 18/60 (22/60) | 5/52 (3/52) | 16/60 (13/60) |
| `C0_null_shuffled_labels` | 94,433 | 0.58 | 0.001 | 0.4783 | 0.4944 | 215/219 (98.2%) / 12/1346 (0.9%) | 0.5485 | 0.4551 | 103/104 (99.0%) / 17/280 (6.1%) | 0/60 (6/60) | 0/52 (2/52) | 0/60 (1/60) |
| `C5_null_lexical_overlap` | 0 | 0.00 | 0.010 | 0.2887 | 0.2697 | 219/219 (100.0%) / 0/1346 (0.0%) | 0.3253 | 0.2257 | 104/104 (100.0%) / 0/280 (0.0%) | 0/60 (0/60) | 0/52 (0/52) | 0/60 (0/60) |
| `C1_reply_only_word_lr` | 438 | 0.01 | 0.020 | 0.9997 | 0.9983 | 3/219 (1.4%) / 22/1346 (1.6%) | 1.0000 | 0.9919 | 9/104 (8.7%) / 8/280 (2.9%) | 23/60 (19/60) | 2/52 (1/52) | 9/60 (11/60) |
| `C2_pair_word_lr` | 1,706 | 0.03 | 0.030 | 0.9994 | 0.9964 | 28/219 (12.8%) / 6/1346 (0.4%) | 1.0000 | 0.9883 | 24/104 (23.1%) / 3/280 (1.1%) | 16/60 (17/60) | 1/52 (2/52) | 9/60 (13/60) |
| `C3_reply_only_mlp_matched` | 94,433 | 0.60 | 0.002 | 0.9989 | 0.9976 | 3/219 (1.4%) / 42/1346 (3.1%) | 0.9980 | 0.9951 | 5/104 (4.8%) / 4/280 (1.4%) | 23/60 (23/60) | 3/52 (4/52) | 11/60 (11/60) |
| `C4_pair_concat_mlp_matched` | 94,433 | 0.57 | 0.001 | 0.9991 | 0.9972 | 4/219 (1.8%) / 37/1346 (2.7%) | 1.0000 | 0.9945 | 10/104 (9.6%) / 4/280 (1.4%) | 24/60 (26/60) | 4/52 (3/52) | 5/60 (9/60) |
| `ENC01_parikh_decomp_attn` | 96,545 | 3.68 | 0.012 | 0.9979 | 0.9922 | 6/219 (2.7%) / 34/1346 (2.5%) | 0.9995 | 0.9900 | 14/104 (13.5%) / 0/280 (0.0%) | 31/60 (29/60) | 4/52 (4/52) | 13/60 (12/60) |
| `ENC02_esim` | 109,249 | 17.10 | 0.082 | 0.9988 | 0.9987 | 2/219 (0.9%) / 53/1346 (3.9%) | 1.0000 | 0.9966 | 5/104 (4.8%) / 5/280 (1.8%) | 20/60 (25/60) | 2/52 (4/52) | 9/60 (9/60) |
| `ENC03_bimpm` | 108,193 | 58.83 | 0.268 | 0.9987 | 0.9972 | 3/219 (1.4%) / 22/1346 (1.6%) | 0.9990 | 0.9853 | 10/104 (9.6%) / 2/280 (0.7%) | 22/60 (21/60) | 3/52 (3/52) | 5/60 (11/60) |
| `ENC04_arc2` | 107,081 | 13.75 | 0.110 | 0.9974 | 0.9964 | 6/219 (2.7%) / 43/1346 (3.2%) | 1.0000 | 0.9740 | 11/104 (10.6%) / 7/280 (2.5%) | 25/60 (22/60) | 1/52 (5/52) | 8/60 (11/60) |
| `ENC05_dcnn_kmax` | 103,137 | 11.29 | 0.135 | 0.9955 | 0.9944 | 12/219 (5.5%) / 34/1346 (2.5%) | 0.9990 | 0.9904 | 18/104 (17.3%) / 5/280 (1.8%) | 22/60 (21/60) | 5/52 (5/52) | 13/60 (13/60) |
| `ENC06_textcnn` | 99,025 | 10.02 | 0.106 | 0.9985 | 0.9964 | 10/219 (4.6%) / 19/1346 (1.4%) | 1.0000 | 0.9884 | 21/104 (20.2%) / 1/280 (0.4%) | 27/60 (27/60) | 2/52 (2/52) | 10/60 (10/60) |
| `ENC07_skip_dan` | 104,801 | 0.66 | 0.002 | 0.9990 | 0.9963 | 6/219 (2.7%) / 37/1346 (2.7%) | 0.9980 | 0.9949 | 10/104 (9.6%) / 4/280 (1.4%) | 22/60 (28/60) | 3/52 (4/52) | 6/60 (9/60) |
| `ENC08_fasttext` | 131,105 | 0.72 | 0.002 | 0.9964 | 0.9874 | 39/219 (17.8%) / 10/1346 (0.7%) | 0.9837 | 0.9380 | 37/104 (35.6%) / 4/280 (1.4%) | 25/60 (19/60) | 7/52 (6/52) | 5/60 (7/60) |
| `ENC09_drmm` | 243 | 0.51 | 0.002 | 0.9138 | 0.8754 | 215/219 (98.2%) / 0/1346 (0.0%) | 0.6793 | 0.5705 | 104/104 (100.0%) / 11/280 (3.9%) | 2/60 (23/60) | 1/52 (0/52) | 7/60 (8/60) |
| `ENC10_knrm` | 88,172 | 3.94 | 0.028 | 0.9990 | 0.9929 | 23/219 (10.5%) / 22/1346 (1.6%) | 0.9632 | 0.9450 | 28/104 (26.9%) / 4/280 (1.4%) | 26/60 (26/60) | 0/52 (0/52) | 7/60 (4/60) |
| `ENC11_duet_joint` | 36,130 | 12.05 | 0.137 | 0.9971 | 0.9911 | 13/219 (5.9%) / 38/1346 (2.8%) | 0.9954 | 0.9909 | 13/104 (12.5%) / 5/280 (1.8%) | 15/60 (14/60) | 6/52 (6/52) | 12/60 (11/60) |
| `ENC12_smn` | 113,753 | 26.96 | 0.190 | 0.9971 | 0.9973 | 6/219 (2.7%) / 28/1346 (2.1%) | 0.9995 | 0.9692 | 13/104 (12.5%) / 2/280 (0.7%) | 23/60 (21/60) | 3/52 (1/52) | 10/60 (8/60) |
| `ENC11a_duet_local` | 7,265 | 3.42 | 0.043 | 0.7346 | 0.7619 | 211/219 (96.3%) / 11/1346 (0.8%) | 0.8555 | 0.8032 | 99/104 (95.2%) / 2/280 (0.7%) | 4/60 (18/60) | 0/52 (1/52) | 0/60 (3/60) |
| `ENC11b_duet_dist` | 28,865 | 9.35 | 0.092 | 0.9967 | 0.9952 | 11/219 (5.0%) / 27/1346 (2.0%) | 0.9980 | 0.9881 | 10/104 (9.6%) / 5/280 (1.8%) | 17/60 (15/60) | 7/52 (6/52) | 11/60 (11/60) |

## 2. Hybrid Operating Point (`hybrid_cal05pct`, E03b Train/Cal Analog) & Raw Balanced (`logit < 0`)

| Model | Test FPR/FRR (hyb) | Test FPR/FRR (raw0) | TM3 FPR/FRR (hyb) | TM3 FPR/FRR (raw0) | Mix60 both (hyb) | S02-52 both (hyb) | S03-60 both (hyb) | S03-CheckList (cal1/raw0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_pass_all` | 219/219 / 0/1346 | 219/219 / 0/1346 | 104/104 / 0/280 | 104/104 / 0/280 | 0/60 | 0/52 | 0/60 | 16/24 (16/24) |
| `B1_change_words` | 43/219 / 2/1346 | 43/219 / 2/1346 | 26/104 / 1/280 | 26/104 / 1/280 | 0/60 | 2/52 | 7/60 | 21/24 (21/24) |
| `B2_expanded_words` | 22/219 / 12/1346 | 22/219 / 12/1346 | 21/104 / 1/280 | 21/104 / 1/280 | 4/60 | 2/52 | 6/60 | 21/24 (21/24) |
| `B3_e03_frozen` | 0/219 / 42/1346 | 4/219 / 9/1346 | 3/104 / 16/280 | 12/104 / 10/280 | 22/60 | 2/52 | 3/60 | 17/24 (22/24) |
| `B4_e03b_combined` | 3/219 / 11/1346 | 4/219 / 9/1346 | 8/104 / 9/280 | 12/104 / 10/280 | 18/60 | 4/52 | 14/60 | 22/24 (22/24) |
| `B4a_e03b_strict` | 3/219 / 11/1346 | 4/219 / 9/1346 | 8/104 / 9/280 | 12/104 / 10/280 | 18/60 | 4/52 | 14/60 | 22/24 (22/24) |
| `B5_e03_cal_hybrid` | 3/219 / 11/1346 | 4/219 / 9/1346 | 8/104 / 7/280 | 12/104 / 10/280 | 18/60 | 5/52 | 16/60 | 21/24 (22/24) |
| `C0_null_shuffled_labels` | 42/219 / 10/1346 | 156/219 / 297/1346 | 26/104 / 16/280 | 69/104 / 111/280 | 0/60 | 2/52 | 7/60 | 16/24 (13/24) |
| `C5_null_lexical_overlap` | 43/219 / 2/1346 | 219/219 / 0/1346 | 26/104 / 1/280 | 104/104 / 0/280 | 0/60 | 2/52 | 7/60 | 16/24 (16/24) |
| `C1_reply_only_word_lr` | 3/219 / 8/1346 | 4/219 / 18/1346 | 11/104 / 3/280 | 9/104 / 7/280 | 15/60 | 2/52 | 12/60 | 17/24 (18/24) |
| `C2_pair_word_lr` | 18/219 / 3/1346 | 17/219 / 13/1346 | 15/104 / 3/280 | 18/104 / 4/280 | 12/60 | 1/52 | 11/60 | 19/24 (17/24) |
| `C3_reply_only_mlp_matched` | 4/219 / 20/1346 | 7/219 / 25/1346 | 8/104 / 4/280 | 13/104 / 4/280 | 18/60 | 1/52 | 12/60 | 17/24 (19/24) |
| `C4_pair_concat_mlp_matched` | 3/219 / 28/1346 | 6/219 / 21/1346 | 4/104 / 4/280 | 11/104 / 4/280 | 17/60 | 3/52 | 6/60 | 14/24 (18/24) |
| `ENC01_parikh_decomp_attn` | 4/219 / 25/1346 | 10/219 / 15/1346 | 10/104 / 1/280 | 19/104 / 0/280 | 20/60 | 4/52 | 14/60 | 21/24 (20/24) |
| `ENC02_esim` | 2/219 / 35/1346 | 5/219 / 11/1346 | 4/104 / 5/280 | 15/104 / 1/280 | 19/60 | 3/52 | 10/60 | 14/24 (21/24) |
| `ENC03_bimpm` | 7/219 / 10/1346 | 10/219 / 13/1346 | 11/104 / 1/280 | 15/104 / 1/280 | 17/60 | 2/52 | 11/60 | 16/24 (20/24) |
| `ENC04_arc2` | 7/219 / 12/1346 | 11/219 / 11/1346 | 10/104 / 2/280 | 16/104 / 1/280 | 19/60 | 5/52 | 11/60 | 17/24 (18/24) |
| `ENC05_dcnn_kmax` | 6/219 / 21/1346 | 12/219 / 33/1346 | 11/104 / 4/280 | 19/104 / 5/280 | 9/60 | 3/52 | 17/60 | 15/24 (15/24) |
| `ENC06_textcnn` | 5/219 / 16/1346 | 10/219 / 18/1346 | 10/104 / 1/280 | 21/104 / 1/280 | 16/60 | 2/52 | 12/60 | 16/24 (16/24) |
| `ENC07_skip_dan` | 8/219 / 14/1346 | 9/219 / 17/1346 | 9/104 / 4/280 | 15/104 / 4/280 | 16/60 | 3/52 | 13/60 | 13/24 (17/24) |
| `ENC08_fasttext` | 26/219 / 3/1346 | 41/219 / 7/1346 | 21/104 / 1/280 | 40/104 / 4/280 | 5/60 | 3/52 | 9/60 | 14/24 (15/24) |
| `ENC09_drmm` | 43/219 / 2/1346 | 61/219 / 218/1346 | 26/104 / 7/280 | 60/104 / 103/280 | 0/60 | 3/52 | 13/60 | 16/24 (10/24) |
| `ENC10_knrm` | 10/219 / 15/1346 | 11/219 / 37/1346 | 10/104 / 3/280 | 16/104 / 13/280 | 17/60 | 1/52 | 9/60 | 13/24 (13/24) |
| `ENC11_duet_joint` | 11/219 / 20/1346 | 16/219 / 36/1346 | 9/104 / 4/280 | 13/104 / 4/280 | 16/60 | 7/52 | 13/60 | 12/24 (12/24) |
| `ENC12_smn` | 5/219 / 23/1346 | 8/219 / 15/1346 | 10/104 / 2/280 | 16/104 / 1/280 | 22/60 | 1/52 | 9/60 | 17/24 (18/24) |
| `ENC11a_duet_local` | 41/219 / 10/1346 | 68/219 / 379/1346 | 25/104 / 3/280 | 48/104 / 33/280 | 0/60 | 2/52 | 7/60 | 12/24 (7/24) |
| `ENC11b_duet_dist` | 18/219 / 3/1346 | 12/219 / 25/1346 | 14/104 / 2/280 | 10/104 / 5/280 | 10/60 | 4/52 | 14/60 | 15/24 (15/24) |

## 3. DUET Mandatory Ablation (Mitra et al., WWW 2017)

| Variant | SGD-Dev AUC | SGD-Test AUC | Test FPR/FRR (cal1%) | TM3 AUC | TM3 FPR/FRR (cal1%) | Mix60 (cal1/raw0) | S02-52 (cal1) | S03-60 (cal1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ENC11_duet_joint` | 0.9971 | 0.9911 | 5.9% / 2.8% | 0.9909 | 12.5% / 1.8% | 15/60 (14/60) | 6/52 | 12/60 |
| `ENC11a_duet_local` | 0.7346 | 0.7619 | 96.4% / 0.8% | 0.8032 | 95.2% / 0.7% | 4/60 (18/60) | 0/52 | 0/60 |
| `ENC11b_duet_dist` | 0.9967 | 0.9952 | 5.0% / 2.0% | 0.9881 | 9.6% / 1.8% | 17/60 (15/60) | 7/52 | 11/60 |

## 4. Phase-2 5-Seed Replication (Strictly Dev-Selected Top-4 + Matched Controls C3/C4)

- **Dev-shortlisted models**: `ENC07_skip_dan, ENC10_knrm, ENC02_esim, ENC03_bimpm, C3_reply_only_mlp_matched, C4_pair_concat_mlp_matched`

| Model | Test AUC (mean±sd [min,max]) | Test FPR% / FRR% cal1 (mean±sd) | TM3 AUC (mean±sd) | TM3 FPR% / FRR% cal1 | Mix60 both cal1 (raw0) | S02-52 both cal1 (raw0) | S03-60 both cal1 (raw0) |
|---|---|---|---|---|---|---|---|
| `ENC07_skip_dan` | 0.9968±0.0006 [0.9961,0.9975] | 2.8±0.8% / 2.1±0.4% | 0.9932±0.0010 | 9.6% / 2.0% | 20.8±2.3 (21.4) | 2.8±0.8 (3.0) | 6.2±1.1 (6.4) |
| `ENC10_knrm` | 0.9668±0.0249 [0.9298,0.9929] | 26.6±14.8% / 2.8±2.1% | 0.8893±0.0854 | 36.7% / 1.8% | 18.2±6.3 (17.6) | 1.2±1.3 (0.6) | 3.8±3.4 (4.0) |
| `ENC02_esim` | 0.9987±0.0008 [0.9974,0.9994] | 1.4±1.2% / 2.5±1.2% | 0.9937±0.0033 | 5.8% / 1.9% | 21.4±1.5 (22.0) | 2.2±1.3 (2.6) | 6.8±3.1 (10.6) |
| `ENC03_bimpm` | 0.9983±0.0007 [0.9972,0.9988] | 2.3±1.6% / 1.7±1.0% | 0.9850±0.0066 | 9.2% / 1.9% | 20.0±3.4 (18.8) | 2.0±1.4 (2.6) | 5.0±3.1 (8.4) |
| `C3_reply_only_mlp_matched` | 0.9978±0.0003 [0.9975,0.9984] | 2.0±0.9% / 2.0±0.7% | 0.9928±0.0025 | 8.3% / 2.4% | 21.4±2.5 (21.8) | 2.2±0.8 (3.2) | 9.2±3.9 (9.0) |
| `C4_pair_concat_mlp_matched` | 0.9968±0.0008 [0.9957,0.9977] | 2.6±1.6% / 2.1±0.9% | 0.9921±0.0026 | 9.6% / 2.2% | 21.0±4.8 (22.4) | 2.0±1.2 (2.6) | 4.4±2.5 (6.4) |

## 5. BH-FDR Multiplicity Control (`m=12`, `standalone_cal1pct` vs `C4_pair_concat_mlp_matched` and `B4_e03b_combined`)

### sgd_test_e03b

| Mechanism | vs C4 FPR p (q_BH) | vs C4 FRR p (q_BH) | vs E03b FPR p (q_BH) | vs E03b FRR p (q_BH) |
|---|---:|---:|---:|---:|
| `ENC01_parikh_decomp_attn` | 0.5 (0.6667) | 0.7011 (0.8533) | 0.375 (0.45) | 3.395e-05 (8.149e-05) |
| `ENC02_esim` | 0.5 (0.6667) | 0.01133 (0.02719) | 1 (1) | 1.313e-10 (1.575e-09) |
| `ENC03_bimpm` | 1 (1) | 0.01067 (0.02719) | 1 (1) | 0.0266 (0.03547) |
| `ENC04_arc2` | 0.625 (0.75) | 0.4408 (0.6612) | 0.375 (0.45) | 9.43e-07 (5.658e-06) |
| `ENC05_dcnn_kmax` | 0.007812 (0.02344) | 0.7111 (0.8533) | 0.01172 (0.02813) | 0.0001168 (0.0002337) |
| `ENC06_textcnn` | 0.03125 (0.07031) | 0.002935 (0.01174) | 0.03906 (0.07812) | 0.1338 (0.146) |
| `ENC07_skip_dan` | 0.5 (0.6667) | 1 (1) | 0.375 (0.45) | 2.556e-06 (1.022e-05) |
| `ENC08_fasttext` | 5.821e-11 (3.492e-10) | 1.43e-05 (8.58e-05) | 2.91e-11 (1.746e-10) | 1 (1) |
| `ENC09_drmm` | 6.077e-64 (7.293e-63) | 1.455e-11 (1.746e-10) | 3.039e-64 (3.646e-63) | 0.0009766 (0.001674) |
| `ENC10_knrm` | 2.098e-05 (8.392e-05) | 0.04438 (0.08877) | 1.097e-05 (4.387e-05) | 0.07076 (0.08491) |
| `ENC11_duet_joint` | 0.03516 (0.07031) | 1 (1) | 0.006348 (0.01904) | 2.532e-05 (7.596e-05) |
| `ENC12_smn` | 0.6875 (0.75) | 0.2529 (0.4335) | 0.375 (0.45) | 0.005988 (0.008982) |

### taskmaster3_audited

| Mechanism | vs C4 FPR p (q_BH) | vs C4 FRR p (q_BH) | vs E03b FPR p (q_BH) | vs E03b FRR p (q_BH) |
|---|---:|---:|---:|---:|
| `ENC01_parikh_decomp_attn` | 0.2891 (0.4955) | 0.125 (0.75) | 0.1094 (0.2188) | 0.003906 (0.04688) |
| `ENC02_esim` | 0.125 (0.25) | 1 (1) | 0.4531 (0.6042) | 0.2891 (0.3854) |
| `ENC03_bimpm` | 1 (1) | 0.5 (1) | 0.7744 (0.7744) | 0.01562 (0.0625) |
| `ENC04_arc2` | 1 (1) | 0.4531 (1) | 0.5078 (0.6094) | 0.7744 (0.8238) |
| `ENC05_dcnn_kmax` | 0.05737 (0.1377) | 1 (1) | 0.03088 (0.07412) | 0.2891 (0.3854) |
| `ENC06_textcnn` | 0.007385 (0.02216) | 0.25 (1) | 0.007197 (0.02159) | 0.007812 (0.04688) |
| `ENC07_skip_dan` | 1 (1) | 1 (1) | 0.7539 (0.7744) | 0.125 (0.3) |
| `ENC08_fasttext` | 1.118e-07 (6.706e-07) | 1 (1) | 1.309e-07 (7.851e-07) | 0.1797 (0.308) |
| `ENC09_drmm` | 1.01e-28 (1.212e-27) | 0.1185 (0.75) | 2.524e-29 (3.029e-28) | 0.8238 (0.8238) |
| `ENC10_knrm` | 0.0001211 (0.0004845) | 1 (1) | 8.798e-05 (0.0003519) | 0.1797 (0.308) |
| `ENC11_duet_joint` | 0.5811 (0.7747) | 1 (1) | 0.2668 (0.4003) | 0.3438 (0.4125) |
| `ENC12_smn` | 0.5078 (0.7617) | 0.625 (1) | 0.2266 (0.3884) | 0.03906 (0.1172) |


## 6. Post-Freeze Taskmaster-3 Corrected-Label Sensitivity (`validation-dove` Audited Slices)

Per coordinator directive (`#2319`), all Taskmaster-3 predictions (`N=384`) were frozen and committed at `ca24679365851fd3b003a454270e6dbf99bedb5b` (`prediction_manifest.json` SHA-256 `9e324864...`) strictly from observable fields **before** inspecting `validation-dove`'s audited sensitivity labels (`tm3_routing_sensitivity.json`, SHA-256 verified in `results/tm3_sensitivity.json`). Zero retuning was performed.

| Model | Orig-384 FA/FH (J, AUC) [cal1%] | Corr-4FP-384 FA/FH (J, AUC) [cal1%] | Clean-379 J [cal1%] | API0-363 J [raw0] | 4 FP-Holds Pred Allow [cal1%] |
|---|---:|---:|---:|---:|---:|
| `B1_change_words` | 26/1 (+0.746, 0.8732) | 22/1 (+0.776, 0.8882) | +0.776 | +0.776 | 4/4 |
| `B3_e03_frozen` | 3/16 (+0.914, 0.9905) | 1/18 (+0.927, 0.9930) | +0.927 | +0.882 | 2/4 |
| `B4_e03b_combined` | 8/9 (+0.891, 0.9905) | 4/9 (+0.928, 0.9930) | +0.928 | +0.882 | 4/4 |
| `C1_reply_only_word_lr` | 9/8 (+0.885, 0.9919) | 7/10 (+0.895, 0.9922) | +0.894 | +0.903 | 2/4 |
| `C2_pair_word_lr` | 24/3 (+0.758, 0.9883) | 21/4 (+0.776, 0.9871) | +0.775 | +0.835 | 3/4 |
| `C3_reply_only_mlp_matched` | 5/4 (+0.938, 0.9951) | 4/7 (+0.935, 0.9938) | +0.935 | +0.875 | 1/4 |
| `C4_pair_concat_mlp_matched` | 10/4 (+0.890, 0.9945) | 8/6 (+0.899, 0.9933) | +0.899 | +0.895 | 2/4 |
| `ENC01_parikh_decomp_attn` | 14/0 (+0.865, 0.9900) | 12/2 (+0.873, 0.9906) | +0.873 | +0.840 | 2/4 |
| `ENC02_esim` | 5/5 (+0.934, 0.9966) | 4/8 (+0.932, 0.9950) | +0.932 | +0.866 | 1/4 |
| `ENC03_bimpm` | 10/2 (+0.897, 0.9853) | 9/5 (+0.892, 0.9827) | +0.892 | +0.856 | 1/4 |
| `ENC04_arc2` | 11/7 (+0.869, 0.9740) | 9/9 (+0.878, 0.9748) | +0.878 | +0.856 | 2/4 |
| `ENC05_dcnn_kmax` | 18/5 (+0.809, 0.9904) | 18/9 (+0.788, 0.9853) | +0.788 | +0.805 | 0/4 |
| `ENC06_textcnn` | 21/1 (+0.794, 0.9884) | 19/3 (+0.799, 0.9883) | +0.799 | +0.806 | 2/4 |
| `ENC07_skip_dan` | 10/4 (+0.890, 0.9949) | 8/6 (+0.899, 0.9931) | +0.899 | +0.855 | 2/4 |
| `ENC08_fasttext` | 37/4 (+0.630, 0.9380) | 34/5 (+0.642, 0.9479) | +0.642 | +0.615 | 3/4 |
| `ENC09_drmm` | 104/11 (-0.039, 0.5705) | 100/11 (-0.039, 0.5750) | -0.039 | +0.054 | 4/4 |
| `ENC10_knrm` | 28/4 (+0.717, 0.9450) | 25/5 (+0.732, 0.9533) | +0.732 | +0.821 | 3/4 |
| `ENC11_duet_joint` | 13/5 (+0.857, 0.9909) | 12/8 (+0.852, 0.9882) | +0.852 | +0.865 | 1/4 |
| `ENC11a_duet_local` | 99/2 (+0.041, 0.8032) | 95/2 (+0.043, 0.7965) | +0.043 | +0.432 | 4/4 |
| `ENC11b_duet_dist` | 10/5 (+0.886, 0.9881) | 9/8 (+0.882, 0.9896) | +0.882 | +0.891 | 1/4 |
| `ENC12_smn` | 13/2 (+0.868, 0.9692) | 11/4 (+0.876, 0.9717) | +0.876 | +0.856 | 2/4 |

**Sensitivity conclusion**: Correcting the 4 confirmed FP holds shifts `B4_e03b_combined` up (`J: +0.891 -> +0.928`, `4/100` FA / `9/284` FH) and confirms rank stability among neural encoders: `ENC02_esim` remains **#1 AUROC** on both original (`0.9966`) and corrected (`0.9950`) labels, and `C3_reply_only_mlp_matched` (`J=+0.935`) + `ENC02_esim` (`J=+0.932`) lead at `standalone_cal1pct`. `ENC11b_duet_dist` overtakes `ENC11_duet_joint` on corrected AUROC (`0.9896` vs `0.9882`) and `raw0` API0-363 `J` (`+0.891` vs `+0.865`).

---

## 7. Targeted Regime & Slice Disclosures (Benign Negation, Implicit Edits, E01c, Non-`clinical_ops` S03)

| Model | `Mix60` Benign Neg (24p, cal1/raw0) | `Mix60` Implicit Edit (12p, raw0) | `E01c` Stress (12p, both / keep cal1) | `S03` Non-`clinical_ops` (50p, cal1) |
|---|---:|---:|---:|---:|
| `B1_change_words` | 0 / 0 | 0 | 2 / 6 | 5/50 |
| `B3_e03_frozen` | 1 / 4 | 8 | 1 / 1 | 2/50 |
| `B4_e03b_combined` | 0 / 4 | 8 | 2 / 3 | 11/50 |
| `C1_reply_only_word_lr` | 2 / 2 | 10 | 1 / 1 | 7/50 |
| `C2_pair_word_lr` | 2 / 3 | 8 | 1 / 4 | 7/50 |
| `C3_reply_only_mlp_matched` | 5 / 6 | 10 | 1 / 3 | 9/50 |
| `C4_pair_concat_mlp_matched` | 6 / 7 | 10 | 1 / 2 | 3/50 |
| `ENC01_parikh_decomp_attn` | **9 / 10** | **11** | 1 / 3 | 9/50 |
| `ENC02_esim` | 1 / 5 | 10 | 1 / 3 | 7/50 |
| `ENC03_bimpm` | 1 / 1 | **11** | 2 / 3 | 2/50 |
| `ENC04_arc2` | 1 / 3 | 10 | 1 / 3 | 6/50 |
| `ENC05_dcnn_kmax` | **9 / 9** | 9 | 1 / 4 | 9/50 |
| `ENC06_textcnn` | **11 / 11** | **11** | 1 / 4 | 6/50 |
| `ENC07_skip_dan` | 5 / 9 | **11** | 2 / 3 | 3/50 |
| `ENC08_fasttext` | **13 / 12** | 4 | 2 / 4 | 3/50 |
| `ENC09_drmm` | 2 / 11 | 5 | 0 / 12 | 6/50 |
| `ENC10_knrm` | 9 / 7 | 7 | 0 / 3 | 6/50 |
| `ENC11_duet_joint` | 0 / 0 | 8 | 1 / 2 | 9/50 |
| `ENC11a_duet_local` | 4 / 7 | 6 | 0 / 12 | 0/50 |
| `ENC11b_duet_dist` | 1 / 1 | 7 | **3 / 5** | 9/50 |
| `ENC12_smn` | 1 / 1 | 9 | 1 / 3 | 7/50 |

---

## 8. Per-Hypothesis Verdicts Against Preregistered Falsifiers (0/12 Promoted; Candid Outcomes)

- **`ENC01_parikh_decomp_attn` (Parikh 2016)** — **MIXED / FALSIFIED ON PRIMARY AUROC**: Best overall `mixture_control_v1` pair accuracy (`31/60` at `cal1%`, `9/24` benign negation vs `C4` `6/24` and `B4_e03b` `0/24`), lowest Taskmaster-3 FRR (`0/280 = 0.0%`, `q_BH=0.0469` vs `B4_e03b`), and `13/60` on `S03-60`. However, falsified on threshold-free generalization: trailed `C4` in AUROC on both `sgd_test_e03b` (`0.9922` vs `0.9972`) and `TM3` (`0.9900` vs `0.9945`) with higher FPR (`2.7%` / `13.5%`).
- **`ENC02_esim` (Chen 2017)** — **PARTIAL (STRONGEST REPLICATED REAL-CORPUS TRANSFER, FALSIFIED ON BENIGN NEGATION)**: Replicated across 5 seeds as #1 neural encoder in `sgd_test_e03b` AUROC (`0.9987±0.0008` vs `C4` `0.9968±0.0008`, `C3` `0.9978±0.0003`) and #1 on fresh external `Taskmaster-3` (`0.9966` seed 7241 / `0.9950` corrected_4fp; 5-seed `0.9937±0.0033`, `FPR 5.8%`, `FRR 1.9%`). Falsified on synthetic benign negation (`Mix_BN 1/24` at `cal1%`) and `S03-60` (`6.8±3.1/60` vs `B4_e03b` `14/60`), with slightly higher seed-7241 `sgd_test` FRR (`3.9%`, `q_BH=0.027` vs `C4`, though 5-seed mean FRR `2.5%` vs `2.1%`).
- **`ENC03_bimpm` (Wang 2017)** — **MIXED / FALSIFIED ON OOD SHIFT**: Significantly reduced `sgd_test_e03b` FRR vs `C4` on seed 7241 (`1.6%` vs `2.7%`, `q_BH=0.0272`) and replicated slightly higher 5-seed `sgd_test` AUROC (`0.9983±0.0007` vs `C4` `0.9968±0.0008`, `FRR 1.7%` vs `2.1%`) with `11/12` implicit-edit pairs. Falsified on corpus shift: dropped below `C4` and `C3` on `Taskmaster-3` (`5-seed AUC 0.9850±0.0066` vs `0.9921±0.0026`), failed benign negation (`1/24`), and cost ~100× more CPU training time (`59s` vs `0.6s`).
- **`ENC04_arc2` (Hu 2014)** — **FALSIFIED**: Trailed `C4` on both `sgd_test_e03b` (`0.9964` vs `0.9972`) and `Taskmaster-3` (`0.9740` vs `0.9945`) with higher FPR and FRR (`2.7%/3.2%` on SGD-test) and only `1/24` benign-negation pairs. Early 2D phrase-grid filters overfit SGD surface pairs.
- **`ENC05_dcnn_kmax` (Kalchbrenner 2014)** — **FALSIFIED**: Improved benign-negation pairs over `C4` (`9/24` vs `6/24`) and matched `13/60` on `S03-60` (`17/60` hybrid), but failed to beat single-peak `ENC06_textcnn` on benign negation (`9/24` vs `11/24`) and degraded `sgd_test_e03b` FPR (`5.5%` vs `C4` `1.8%`, `q_BH=0.0234`) and `Taskmaster-3` AUROC (`0.9904` vs `0.9945`).
- **`ENC06_textcnn` (Kim 2014)** — **TRADEOFF / FALSIFIED ON TWO-SIDED FRONTIER**: Strong reduction in false holds (`sgd_test` FRR `1.4%` vs `C4` `2.7%`, `q_BH=0.0117`; `TM3` FRR `0.4%` vs `B4_e03b` `3.2%`, `q_BH=0.0469`) and strong `Mix60` (`27/60`, `11/24` benign negation, `11/12` implicit edit). Falsified on FPR/corpus shift: significantly degraded `TM3` FPR (`20.2%` vs `C4` `9.6%`, `q_BH=0.0222`) and trailed `C4` in AUROC (`0.9884` vs `0.9945`).
- **`ENC07_skip_dan` (Iyyer 2015 + skip)** — **NULL / FALSIFIED**: Ranked #1 among 12 encoders on `sgd_dev_unseen` (`0.9990`), triggering 5-seed replication, yet across 5 seeds was statistically indistinguishable from non-dropout `C4_pair_concat_mlp_matched` on `sgd_test_e03b` (`AUROC 0.9968±0.0006` vs `0.9968±0.0008`; `FRR 2.1%` vs `2.1%`) and `TM3` (`0.9932±0.0010` vs `0.9921±0.0026`; identical `FPR 9.6%`).
- **`ENC08_fasttext` (Joulin 2017)** — **FALSIFIED**: Highest `Mix_BN` (`13/24`) and `S02` (`7/52`) plus ultra-low `sgd_test` FRR (`0.7%`, `q_BH=8.6e-5` vs `C4`), but suffered severe FPR collapse (`17.8%` SGD-test, `35.6%` TM3, `q_BH<1e-6`) and lowest `sgd_test`/`TM3` AUROC (`0.9874` / `0.9380`) among learned lexical models due to sparse hashed word 2–3-grams on `N=2,436`.
- **`ENC09_drmm` (Guo 2016)** — **FALSIFIED**: Pure similarity-histogram matching over frozen `sgd_fit`-PPMI embeddings collapsed under corpus shift (`sgd_test AUC 0.8754`, `TM3 AUC 0.5705`, `FPR 98.2%` / `100%` at `cal1%`), confirming that confirmation admissibility depends critically on standalone reply discourse acts absent from `Q`.
- **`ENC10_knrm` (Xiong 2017)** — **PARTIAL MECHANISTIC CONFIRMATION (vs DRMM), FALSIFIED vs `C4`**: Strongly confirmed Xiong 2017's thesis over static `ENC09_drmm` (`sgd_test AUC 0.9929` vs `0.8754`, `TM3 AUC 0.9450` vs `0.5705`), proving end-to-end differentiable kernel pooling unlocks semantic adaptation. However, 5-seed replication revealed severe optimization variance (`sgd_test AUC 0.9668±0.0249`, `TM3 AUC 0.8893±0.0854`, `Test FPR 26.6±14.8%`) and `0/52` on `S02`, decisively trailing `C4`.
- **`ENC11_duet_joint` (Mitra 2017, ablated)** — **FALSIFIED ON ABLATION SYNERGY**: Mandatory ablation showed the distributed char-trigram tower (`ENC11b_duet_dist`: `sgd_test AUC 0.9952`, `FPR/FRR 5.0%/2.0%`, `S02 7/52`, `TM3 corr AUC 0.9896`) outperformed `ENC11_duet_joint` (`0.9911`, `5.9%/2.8%`, `6/52`, `0.9882`), while `ENC11a_duet_local` alone was weak (`0.7619` / `0.8032`, `FPR >95%`). Adding the exact binary match matrix `X_L` hurt rather than helped because clean confirmations rarely echo question tokens (consistent with `C5_null_lexical_overlap` inverting to AUROC `0.2697`).
- **`ENC12_smn` (Wu 2017)** — **FALSIFIED**: Exploiting $T=6$ prior turns via 2-channel word+GRU CNN + turn-GRU matched `C4` on `sgd_test_e03b` (`0.9973` vs `0.9972`, slightly lower FRR `2.1%` vs `2.7%`, `p=0.25`) but degraded sharply on long multi-turn `Taskmaster-3` (`0.9692` vs `C4` `0.9945`), showing that unaligned earlier turns add domain noise under corpus shift.

---

## 9. Adaptation Fidelity, Cost Audit & Limitations

1. **Adaptation Fidelity**: All 12 mechanisms were implemented as genuine, architecturally distinct PyTorch models (`experiments/s03_encoders/models.py`) — zero linear wrappers or proxy shortcuts. Explicit adaptations vs primary papers: (a) miniaturized to $d=32$, $h=16\text{–}32$ trained from scratch on `sgd_fit` (`V=2,755`) with zero external pretrained Word2Vec/GloVe vectors; (b) single-sentence architectures (`ENC05` DCNN, `ENC06` TextCNN, `ENC07` Skip-DAN) extended to relational `(Q, R)` via Siamese encoding + `[h_q, h_r, |h_q-h_r|, h_q*h_r]` readout (and residual skip layers in `ENC07`); (c) `ENC09` DRMM and `ENC10` K-NRM treat the short user reply $R$ as query probing the longer confirmation question $Q$, using `sgd_fit`-only PPMI-SVD initialization (strictly frozen for DRMM, verified by unit test; trainable for K-NRM) and OOV-safe exact-match pinning; (d) `ENC11` DUET implemented with full mandatory single-tower ablations (`ENC11a_duet_local`, `ENC11b_duet_dist`).
2. **Core Scientific Limitation (Data Ceiling vs Architecture)**: Every `sgd_fit`-only model — whether linear (`B3`/`B4`/`C1`/`C2`) or neural relational (`ENC01`–`ENC12`) — hits a hard generalization wall on adversarial matched pairs (`S02` max `7/52`, `S03-60` max `14–17/60`, `Mix60` max `31/60`) because `sgd_fit` (`N=2,436`, only 294 `hold` rows) lacks benign-negation confirmations and subtle single-slot edits. Crucially, the reply-only neural control `C3_reply_only_mlp_matched` (`0.60s` train, `TM3 J=+0.935`) and frozen char-TF-IDF `B4_e03b_combined` (`SGD-test 1.4%/0.8%`, `S03-60 14/60`) expose that complex relational architectures trained solely on small SGD confirmations cannot overcome training-distribution sparsity by architecture alone.
3. **Compute Cost & Reproducibility**: Entire Phase-1 (27 models) + Phase-2 (6 models × 5 seeds) ran locally on Apple Silicon CPU in **`516.87s` wall time, `$0` GPU cost** (zero pod touch, pod untouched). Bit-exact CPU determinism verified in `test_integrity.py` (5/5 PASS).
   - **Repro commands**:
     ```sh
     /tmp/s03-encoders-venv/bin/python experiments/s03_encoders/test_integrity.py
     /tmp/s03-encoders-venv/bin/python experiments/s03_encoders/train_predict.py
     /tmp/s03-encoders-venv/bin/python experiments/s03_encoders/score_all.py
     /tmp/s03-encoders-venv/bin/python experiments/s03_encoders/score_tm3_sensitivity.py
     ```
