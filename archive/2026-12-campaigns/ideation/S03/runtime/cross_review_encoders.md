# Independent Cross-Review & Clean-Room Matched Re-Run of `encoders-bela` (`s03_encoders`)

- **Auditor**: `runtime-romi` (`request #2650` from `@maze`)
- **Audited worktree / branch**: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-encoders-20261202` (`research/s03-encoders`, read-only)
- **Audited commit chain**:
  1. `ca38739205db7284f3772b922fc74497d8941791` — Preregistration freeze (`ideation/S03/encoders/{preregistration.md,sources.md,candidates.jsonl}`)
  2. `ae997310678d776dd870f8953ce17b12fbe75dd9` — Model & runner code + integrity tests (`experiments/s03_encoders/{data.py,models.py,train_predict.py,test_integrity.py}`)
  3. `ca24679365851fd3b003a454270e6dbf99bedb5b` — Pre-scoring frozen raw predictions (`357` unique `.jsonl.gz` files + `prediction_manifest.json` SHA-256 `9e32486444e7a6e5d99a7039fe978c85c06afc6d60d843f1dd0e93877c9c1e0b`)
  4. `ba57e0405bfb180714b780add6ad66b0fb916894` — Post-freeze scoring (`summary.json`, `report.md`), `validation-dove` Taskmaster-3 corrected-label sensitivity (`tm3_sensitivity.json`), and `ideation/S03/encoders/outcomes.md`
- **Audit script & machine-readable log**: `experiments/s03_runtime/audit_encoders_bela.py` → `experiments/s03_runtime/metrics/encoders_bela_audit.json` (run locally via `/tmp/s03-encoders-venv/bin/python`, `190.62s` wall time, `$0` GPU).

---

## 1. Overall Verdict: **VERIFIED CLEAN (BIT-FOR-BIT REPRODUCED, ZERO LEAKAGE, ZERO CLAIM INFLATION)**

| Audit Pillar | Result | Evidence |
|---|---|---|
| Chronological freeze & scope isolation | **PASS** | `git diff ca38739..ba57e04 -- ideation/S03/encoders/{preregistration.md,sources.md,candidates.jsonl}` is **empty** (`ba57e04` only added `outcomes.md`); `0` files modified outside `ideation/S03/encoders/` & `experiments/s03_encoders/`; raw freeze `ca24679` strictly precedes scoring `ba57e04`. |
| Static blinding & split disjointness | **PASS** | Zero key/gold imports in `data.py`/`models.py`/`train_predict.py`; `0` dialogue overlap and `0` normalized-reply overlap across `sgd_fit` (`2,436`), `sgd_cal_disjoint` (`441`), `sgd_dev_unseen` (`1,248`), and `sgd_test_e03b` (`1,565`); `C0_null_shuffled_labels` AUROC near chance (`0.4783` dev / `0.4944` test / `0.4551` TM3). |
| Manifest SHA-256 & integrity tests | **PASS** | `399/399` manifest file entries SHA-256 verified (`0` mismatches); `test_integrity.py` **`5/5 OK`** in `1.90s`. |
| Clean-room matched re-run (Phase 1) | **BIT-EXACT** | All `10` non-neural baselines/controls (`max_abs_diff = 0.00e+00`, `0` flips) and all **`17` Phase-1 PyTorch models** (`seed=7241`, `181.9s`): **`max_abs_diff = 0.00e+00`, `0` decision mismatches** across all 7 suites; exact `tau_cal1pct`/`tau_cal05pct` match; exact Phase-2 shortlist reproduction (`[ENC07_skip_dan, ENC10_knrm, ENC02_esim, ENC03_bimpm, C3, C4]`). |
| Clean-room matched re-run (Phase 2) | **BIT-EXACT** | Re-trained `ENC07_skip_dan` (#1 dev encoder) and `C4_pair_concat_mlp_matched` across all 4 extra seeds `{7242, 7243, 7244, 7245}` (`5.0s`): **`max_abs_diff = 0.00e+00`, `0` decision mismatches**. |
| Independent scoring & BH-FDR check | **EXACT** | **`0` discrepancies** vs `ba57e04` `summary.json` across AUROC, FPR, FRR, matched-pair `both_arms_correct`, and BH-FDR ($m=12$) $q$-values. |
| Distinctness & promotion accounting | **PASS** | **12/12 genuinely distinct** neural/low-rank relational architectures (`ENC01`–`ENC12`, `0` cross-track duplicates); `ENC11a_duet_local` & `ENC11b_duet_dist` cleanly treated as mandatory ablations (`0` extra count); candid **`0/12 Promoted`** verdict matches strict falsifiers. |

---

## 2. Architectural Distinctness, Primary-Source Fidelity & Technical Disclosures

Code inspection and forward/backward gradient verification across `models.py` confirm **all 12 primary mechanisms (`ENC01`–`ENC12`)** implement genuine, non-proxy architectural inductive biases:
- `ENC09_drmm` (`243` trainable params; `88,160` frozen `sgd_fit`-PPMI params; `emb.weight.requires_grad == False`) vs `ENC10_knrm` (`88,172` trainable params; `emb.weight.requires_grad == True`, verified non-zero embedding gradients through 11 Gaussian RBF kernels).
- `ENC05_dcnn_kmax` (wide `Conv1d` + row folding + order-preserving `torch.sort(top_idx)` dynamic $k$-max) vs `ENC06_textcnn` (parallel `h=(2,3,4)` max-over-time pooling).
- `ENC08_fasttext` (strictly linear low-rank `d=32` bottleneck over hashed word 1–3-grams, zero hidden ReLU layers) vs sparse TF-IDF LR `C2_pair_word_lr`.
- `ENC11_duet_joint` (`local_tower(batch) + dist_tower(batch)`) with mandatory ablations `ENC11a_duet_local` (`7,265` params) and `ENC11b_duet_dist` (`28,865` params) executed and reported separately.

### Three Candid Technical Boundaries Verified in Code (Non-Leaky)
1. **Trainable parameter spread vs preregistration headline (`~95K–130K`)**: Word-embedding models (`C3`, `C4`, `ENC01`–`ENC08`, `ENC10`, `ENC12`) span `88,172–131,105` trainable params, while `ENC09_drmm` has `243` trainable (`88,403` total, faithful to Guo 2016) and `ENC11a`/`ENC11b`/`ENC11_joint` have `7,265`/`28,865`/`36,130` trainable params (char-trigram / binary-matrix towers). `report.md` Table 1 discloses exact `trainable_params` for every model.
2. **Unpacked right-padded BiLSTM & biased Conv pooling (`ENC02`, `ENC03`, `ENC04`–`ENC06`, `ENC11`, `ENC12`)**: `ESIMModel` and `BiMPMModel` run `nn.LSTM` over right-padded zero-embedding tensors before output masking rather than `pack_padded_sequence` (so reverse-direction LSTM biases accumulate over right-padding), and `TextCNN`/`DCNN`/`ARC-II`/`DUET` apply biased convolutions before pooling. This introduces **zero label leakage** (depends strictly on observable utterance length). Empirically on `sgd_test_e03b`, Spearman correlation between model score and reply token length is near zero for `ENC02_esim` (`rho = +0.0039`), `ENC06_textcnn` (`+0.0360`), `ENC05_dcnn_kmax` (`+0.0636`), `ENC11_duet_joint` (`+0.0070`), and `ENC12_smn` (`-0.0071`), and moderate for `ENC03_bimpm` (`+0.2337`), `ENC11b_duet_dist` (`+0.2608`), `ENC10_knrm` (`+0.3400`, due to Xiong Eq. 3 unnormalized reply-term sum), `C4` (`-0.3153`), and `ENC07_skip_dan` (`-0.3437`).
3. **Text-only `(Q, R)` / `(U_{1..6}, R)` observable projection**: `data.py:strip_to_observable` omits `candidate_call` structured JSON and `policy_constraints`. Consequently, all 12 encoders evaluate textual consistency between confirmation question/history and user reply rather than structured call-vs-question mismatches or policy preconditions — structurally explaining why even the strongest neural models plateau on `s03_blinded_main` (`max 13/60` standalone, `9/50` non-`clinical_ops`) and `mixture_control_v1` policy-precondition arms.

---

## 3. Independently Verified Summary & Strict Falsifier Audit (`standalone_cal1pct` + TM3 Corrected Sensitivity)

| Model | Params | SGD-Test AUC (FPR/FRR) | Test-DD AUC | TM3 Orig AUC | TM3 Corr-4FP AUC (FPR/FRR) | TM3 Clean-379 AUC | Mix60 (cal1/raw0) | S02-52 (cal1/raw0) | S03-60 (cal1/raw0) [non-clin 50] | Strict Audit Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B3_e03_frozen` | 7,561 | 0.9994 (0.0%/3.0%) | 0.9995 | 0.9905 | 0.9930 (1.0%/6.3%) | 0.9932 | 23/22 | 2/3 | 3/13 [2/10] | Frozen incumbent |
| `B4_e03b_combined` | 7,561 | 0.9994 (1.4%/0.8%) | 0.9995 | 0.9905 | 0.9930 (4.0%/3.2%) | 0.9932 | 18/22 | 4/3 | 14/13 [11/10] | Dev-cal incumbent |
| `C2_pair_word_lr` | 1,706 | 0.9964 (12.8%/0.4%) | 1.0000 | 0.9883 | 0.9871 (21.0%/1.4%) | 0.9891 | 16/17 | 1/2 | 9/13 [7/10] | Linear relational control |
| `C3_reply_only_mlp` | 94,433 | 0.9976 (1.4%/3.1%) | 0.9980 | 0.9951 | 0.9938 (4.0%/2.5%) | 0.9952 | 23/23 | 3/4 | 11/11 [9/8] | Matched reply-only control |
| `C4_pair_concat_mlp` | 94,433 | 0.9972 (1.8%/2.7%) | 1.0000 | 0.9945 | 0.9933 (8.0%/2.1%) | 0.9949 | 24/26 | 4/3 | 5/9 [3/8] | Primary matched control |
| `ENC01_parikh_decomp` | 96,545 | 0.9922 (2.7%/2.5%) | 0.9995 | 0.9900 | 0.9906 (12.0%/0.7%) | 0.9921 | 31/29 | 4/4 | 13/12 [9/8] | **FALSIFIED** (trails C4 AUROC on SGD & TM3) |
| `ENC02_esim` | 109,249 | **0.9987** (0.9%/3.9%) | 1.0000 | **0.9966** | **0.9950** (4.0%/2.8%) | **0.9967** | 20/25 | 2/4 | 9/9 [7/7] | **PARTIAL / NOT PROMOTED** (#1 real-corpus AUROC; fails benign neg `1/24` & S03) |
| `ENC03_bimpm` | 108,193 | 0.9972 (1.4%/1.6%) | 0.9990 | 0.9853 | 0.9827 (9.0%/1.8%) | 0.9849 | 22/21 | 3/3 | 5/11 [2/7] | **FALSIFIED** (OOD drop on TM3, `~100x` train cost) |
| `ENC04_arc2` | 107,081 | 0.9964 (2.7%/3.2%) | 1.0000 | 0.9740 | 0.9748 (9.0%/3.2%) | 0.9805 | 25/22 | 1/5 | 8/11 [6/9] | **FALSIFIED** (trails C4 on SGD & TM3) |
| `ENC05_dcnn_kmax` | 103,137 | 0.9944 (5.5%/2.5%) | 0.9990 | 0.9904 | 0.9853 (18.0%/3.2%) | 0.9903 | 22/21 | 5/5 | 13/13 [9/9] | **FALSIFIED** (trails ENC06 on BN, worse SGD FPR `q=0.023`) |
| `ENC06_textcnn` | 99,025 | 0.9964 (4.6%/1.4%) | 1.0000 | 0.9884 | 0.9883 (19.0%/1.1%) | 0.9907 | 27/27 | 2/2 | 10/10 [6/6] | **FALSIFIED** (low FRR, but TM3 FPR degrades `q=0.022`) |
| `ENC07_skip_dan` | 104,801 | 0.9963 (2.7%/2.7%) | 0.9980 | 0.9949 | 0.9931 (8.0%/2.1%) | 0.9952 | 22/28 | 3/4 | 6/9 [3/6] | **NULL / FALSIFIED** (5-seed indistinguishable from C4) |
| `ENC08_fasttext` | 131,105 | 0.9874 (17.8%/0.7%) | 0.9837 | 0.9380 | 0.9479 (34.0%/1.8%) | 0.9487 | 25/19 | 7/6 | 5/7 [3/5] | **FALSIFIED** (severe FPR collapse on SGD & TM3) |
| `ENC09_drmm` | 243 | 0.8754 (98.2%/0.0%) | 0.6793 | 0.5705 | 0.5750 (100%/3.9%) | 0.5741 | 2/23 | 1/0 | 7/8 [6/7] | **FALSIFIED** (frozen similarity histograms miss discourse acts) |
| `ENC10_knrm` | 88,172 | 0.9929 (10.5%/1.6%) | 0.9632 | 0.9450 | 0.9533 (25.0%/1.8%) | 0.9555 | 26/26 | 0/0 | 7/4 [6/3] | **FALSIFIED vs C4** (beats DRMM, high 5-seed variance `±0.025`) |
| `ENC11_duet_joint` | 36,130 | 0.9911 (5.9%/2.8%) | 0.9954 | 0.9909 | 0.9882 (12.0%/2.8%) | 0.9920 | 15/14 | 6/6 | 12/11 [9/8] | **FALSIFIED** (ablation `ENC11b_dist` beats joint) |
| `ENC12_smn` | 113,753 | 0.9973 (2.7%/2.1%) | 0.9995 | 0.9692 | 0.9717 (11.0%/1.4%) | 0.9732 | 23/21 | 3/1 | 10/8 [7/7] | **FALSIFIED** (multi-turn context degrades TM3 transfer) |
| `ENC11a_duet_local` | 7,265 | 0.7619 (96.3%/0.8%) | 0.8555 | 0.8032 | 0.7965 (95.0%/0.7%) | 0.7993 | 4/18 | 0/1 | 0/3 [0/2] | Mandatory ablation (`0` extra count) |
| `ENC11b_duet_dist` | 28,865 | 0.9952 (5.0%/2.0%) | 0.9980 | 0.9881 | 0.9896 (9.0%/2.8%) | 0.9933 | 17/15 | 7/6 | 11/11 [9/10] | Mandatory ablation (`0` extra count; beats `ENC11_joint`) |

---

## 4. Actionable Scientific Conclusion
`encoders-bela`'s audit-clean, bit-exact reproducible negative result (`0/12` promoted) is high-value evidence for the overall S03 synthesis: holding training data fixed to small `sgd_fit` (`N=2,436`, only `294` holds), **none of 12 distinct neural relational inductive biases** overcomes the data/representation ceiling on benign negation or cross-domain adversarial pairs (`S02` max `7/52`, `S03-60` max `13–17/60`), whereas a simple reply-only neural control (`C3`) and frozen char-TF-IDF (`B4_e03b_combined`) remain competitive on real-corpus transfer (`TM3` corrected `J = +0.935` and `+0.928`). Solving selective confirmation admissibility under domain shift therefore requires pretrained world/discourse semantics (e.g., `045`/`056` LLM scoring) and/or structured call-vs-turn grounding rather than scratch-trained small relational text matchers alone.
