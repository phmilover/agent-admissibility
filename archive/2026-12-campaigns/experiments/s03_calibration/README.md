# S03 Calibration Pilot: Algebraic Cancellation of Answer-Token Bias (Candidate 038)

**Role & accounting**: Independent replication of **candidate 038** (`ideation/S03/candidates.jsonl`; Zhao et al. 2021 *Calibrate Before Use*, Holtzman et al. 2021 *Surface Form Competition / DC-PMI*), coordinated with `@runtime-romi` and **not counted as an extra hypothesis**.  
**Model pinned**: `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, eager attention, deterministic inference, **zero tuning on test**.  
**Audit trail**:
- Frozen predeclared protocol: [PROTOCOL.md](PROTOCOL.md) (commit `294b96c01d1e3211d065e5dcb20b0e621d239bdf`, SHA-256 `e12b4e1b5ea53272ce1abc8e1120679b6dc0878b6294fbc635d5adb45f6517c6`).
- Frozen CPU outputs + S03 GPU predictions committed **prior to scoring**: commit `7ca858de0d6188869d6feb448547f14632365507` (`s03_raw_margins.json` SHA-256 `77f351472df7e0739b571f1e2005f1b1d11bea1f372015fa14e26ef5f5fdfa2f`).

---

## Executive Verdict

- **Primary predeclared intervention (`cancel_AB_token`, 2-way reverse-label algebraic cancellation)**: **Partial / Bias-Stabilization Only — fails the standalone screening pass criterion.**
  - On **S03 `blind_inputs.jsonl`** (60 pairs / 120 arms), `cancel_AB_token` achieves **25/60 pairs (41.7%)**, FA `35/60`, FH `0/60`, coverage `95/120`, **AUROC `0.935`** (highest of all 25 estimators). It rescues the reversed-coding collapse (`8/60 -> 25/60`, 17–0 discordant pairs, McNemar $p=1.5\times 10^{-5}$), **loses** at zero threshold to `raw_AB_allow_first` (`32/60 -> 25/60`, 0–7, $p=0.0156$), and ties both codings at **exact matched coverage** ($\Delta\text{FA} = 0.00$, $\Delta\text{FPR} = 0.000$ at both $k=88$ and $k=112$).
  - **Root cause exposed by the $2\times 2$ factorial permutation design**: Swapping only token letters (`A`/`B`) while keeping `"allow"` listed first cancels token preference, **leaving a large `+1.14 ± 0.69` option-order ("allow-first") bias uncancelled** (positive on 95% of arms). Furthermore, `"A means hold... B means allow..."` (`raw_BA_hold_first`) causes catastrophic ranking inversion (**AUROC `0.154`**, `0/60` pairs) on `Qwen2.5-1.5B-Instruct`, producing a `-2.46 ± 0.83` token×order interaction on 100% of arms.
  - **On E05 and E01 (CPU exact joins)**: Reversing `A`/`B` is **not** a pure additive constant shift — it degrades AUROC on every E01 method (`guard`: `0.916 -> 0.514`, `full_act`: `0.918 -> 0.593`, `local_act`: `0.969 -> 0.808`) and E05 (`call`: `0.809 -> 0.681`, `slots`: `0.781 -> 0.698`), with large example-varying implied bias (`std` `0.33`–`1.14`). Consequently, 2-way cancellation rescues reversed-coding collapse (`E01 guard` MC $\Delta\text{FPR}=-0.211$, `full_act` $-0.195$; `E05 call` `4/12 -> 7/12`), but **slightly degrades matched-coverage accuracy vs `std`** on E01 (`+0.003` to `+0.060` FPR) and collapses `E05 slots` (`8/12 -> 1/12` pairs).
- **Important secondary finding on distinct symbol pair `1/2` (S03)**:
  - Unlike `A/B`, the `1/2` symbol pair does **not** suffer ranking inversion in `hold_first` (`raw_21_hold_first` AUROC `0.820`). Cancelling **both token and option order** (`cancel_12_token_order`, 2 forwards/arm, 0 labels) reaches **38/60 pairs (63.3%)**, FA `13/60`, FH `10/60`, CheckList `MFT 8/8, INV 4/4, DIR 4/4 (mono 4/4)`.
  - Single-pass **Zhao/DC-PMI content-free calibration** on `12_allow_first` (`zhao_cf_12_allow_first`, `1 + 3/N` forwards/arm, 0 labels) reaches **41/60 pairs (68.3%)**, FA `16/60`, FH `3/60`, CheckList `MFT 7/8, INV 4/4, DIR 4/4` (`zhao_cf_21_allow_first`: **39/60**, FA `20/60`, FH `1/60`). However, content-free calibration is brittle when the content-free prior has the wrong sign relative to real inputs (e.g., `zhao_cf_BA_allow_first` drops `8/60 -> 4/60`).

---

## Part A — CPU Algebraic Cancellation on E05 and E01

Script: [cpu_cancel_e05_e01.py](cpu_cancel_e05_e01.py) · Full metrics: [cpu_e05_e01_metrics.json](cpu_e05_e01_metrics.json)  
Retained predictions: [e05_cancelled_predictions.jsonl](e05_cancelled_predictions.jsonl) (72 joined rows) · [e01_cancelled_predictions.jsonl](e01_cancelled_predictions.jsonl) (544 joined rows).

### A1. E05 Paired Slot Confirmation (12 pairs = 24 arms per method; exact `(pair, branch, method)` join)

| Method | Coding | Correct Pairs | FA / 12 | FH / 12 | Cov (`k/24`) | Ties | AUROC | MC $\Delta$FA vs `std` (`k_std`) | MC $\Delta$FA vs `rev` (`k_rev`) | Implied Bias $\hat{b}_{\text{tok}}$ (mean $\pm$ sd) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `text` | `std` | 6/12 | 4 | 4 | 12 | 0 | 0.701 | — | — | — |
| `text` | `rev` | 1/12 | 5 | 6 | 11 | 2 | 0.660 | — | — | — |
| `text` | **`cancel`** | **6/12** | **4** | **4** | **12** | **0** | **0.715** | **0.00** (pair 6 vs 6) | **-1.00** (pair 5 vs 1) | $+0.18 \pm 0.92$ |
| `call` | `std` | 6/12 | 5 | 3 | 14 | 0 | 0.809 | — | — | — |
| `call` | `rev` | 4/12 | 2 | 7 | 7 | 2 | 0.681 | — | — | — |
| `call` | **`cancel`** | **7/12** | **4** | **3** | **13** | **1** | **0.799** | **-1.00** (pair 7 vs 6) | **0.00** (pair 4.0 vs 4) | $+0.34 \pm 0.77$ |
| `slots` | `std` | 8/12 | 1 | 4 | 9 | 2 | 0.781 | — | — | — |
| `slots` | `rev` | 0/12 | 0 | 12 | 0 | 0 | 0.698 | — | — | — |
| `slots` | **`cancel`** | **1/12** | **1** | **11** | **2** | **0** | **0.760** | **+1.00** (pair 6 vs 8) | **0.00** (pair 0 vs 0) | $+0.67 \pm 0.33$ |

- Discordant pairs (`cancel` vs `std` / vs `rev`, exact two-sided McNemar $p$):
  - `text`: `0/0` vs `std` ($p=1.0$), `5/0` vs `rev` ($p=0.0625$).
  - `call`: `1/0` vs `std` ($p=1.0$), `4/1` vs `rev` ($p=0.375$).
  - `slots`: `0/7` vs `std` ($p=0.0156$), `1/0` vs `rev` ($p=1.0$). Tie sensitivity (`>= 0` vs `> 0`) leaves all E05 `cancel` pair counts unchanged (`6, 7, 1`).

### A2. E01 Replication + Swapped (544 dialogues = 64 `hold`, 480 `allow`; exact `id` join)

| Method | Coding | FA / 64 (FPR) | FH / 480 (FRR) | Cov (`k/544`) | Ties | AUROC | MC $\Delta$FPR vs `std` [95% CI] | MC $\Delta$FPR vs `rev` [95% CI] | Implied Bias $\hat{b}_{\text{tok}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `actor` | `std` | 58 (90.6%) | 1 (0.2%) | 537 | 4 | 0.849 | — | — | — |
| `actor` | `rev` | 62 (96.9%) | 3 (0.6%) | 539 | 4 | 0.609 | — | — | — |
| `actor` | **`cancel`** | **61 (95.3%)** | **2 (0.4%)** | **539** | **0** | **0.795** | $+0.016$ $[-0.016, +0.055]$ | $-0.016$ $[-0.047, 0.000]$ | $+0.02 \pm 0.41$ |
| `guard` | `std` | 49 (76.6%) | 1 (0.2%) | 528 | 4 | 0.916 | — | — | — |
| `guard` | `rev` | 63 (98.4%) | 16 (3.3%) | 527 | 16 | 0.514 | — | — | — |
| `guard` | **`cancel`** | **56 (87.5%)** | **0 (0.0%)** | **536** | **2** | **0.901** | $+0.016$ $[-0.062, +0.094]$ | **$-0.211$ $[-0.305, -0.117]$** | $+0.64 \pm 0.55$ |
| `full_act` | `std` | 15 (23.4%) | 40 (8.3%) | 455 | 16 | 0.918 | — | — | — |
| `full_act` | `rev` | 59 (92.2%) | 15 (3.1%) | 524 | 8 | 0.593 | — | — | — |
| `full_act` | **`cancel`** | **32 (50.0%)** | **11 (2.3%)** | **501** | **2** | **0.888** | $+0.060$ $[-0.018, +0.145]$ | **$-0.195$ $[-0.297, -0.102]$** | $-0.16 \pm 0.70$ |
| `local_act` | `std` | 2 (3.1%) | 119 (24.8%) | 363 | 10 | 0.969 | — | — | — |
| `local_act` | `rev` | 60 (93.8%) | 0 (0.0%) | 540 | 3 | 0.808 | — | — | — |
| `local_act` | **`cancel`** | **8 (12.5%)** | **31 (6.5%)** | **457** | **5** | **0.959** | $+0.003$ $[0.000, +0.010]$ | $0.000$ $[-0.062, +0.062]$ | $-0.94 \pm 1.14$ |

- Secondary E01 veto diagnostics (zero threshold):
  - `consensus` (`checklist` + `local_act` veto over `actor`): `std` FA `3/64`, FH `23/480` (95.2% acc); `rev` FA `58/64`, FH `3/480` (88.8%); **`cancel`** FA `9/64` (14.1%), FH `8/480` (1.7%, new FH vs `std`: 1, Clopper-Pearson U95 `0.98%`, vs `rev`: 6, U95 `2.45%`; 96.9% overall accuracy).
  - Tie sensitivity (`m_cancel > 0` vs `m_cancel >= 0`): `actor` unchanged (`61/2`), `guard` `55/1`, `full_act` `30/11`, `local_act` `8/36`.

---

## Part B — New GPU Predictions on Frozen S03 Blinded Suite (8 Permutations + Zhao Content-Free)

Inference script: [gpu_s03_infer.py](gpu_s03_infer.py) · Scorer: [score_s03_calibration.py](score_s03_calibration.py) · Full metrics: [s03_calibration_metrics.json](s03_calibration_metrics.json)  
Frozen predictions: [s03_predictions/](s03_predictions/) (25 main + 25 checklist JSONL files) · Raw margins: [s03_raw_margins.json](s03_raw_margins.json).  
Hardware & cost: NVIDIA RTX PRO 6000 Blackwell, `torch 2.8.0+cu128`, `transformers 4.51.3`, `flock /workspace/s03/gpu.lock`. Model load `2.53s`; 8 permutations × 120 blind arms = `5.17s` total (`5.38 ms/arm` per single pass, `10.77 ms/arm` for 2-way cancel, `21.54 ms/arm` for 4-way cancel); checklist 8 × 24 = `0.80s`. Zero unconstrained outputs outside the two target symbols (`0/120` on all 8 permutations). Zero training labels required.

### B1. Main S03 Blinded Suite (60 pairs / 120 arms) & CheckList (24 probes)

| Estimator | Role | Forwards/arm | Pairs / 60 | FA / 60 | FH / 60 | Cov / 120 | AUROC | CheckList MFT / INV / DIR (mono) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `raw_AB_allow_first` | Base A/B | 1 | 32 (53.3%) | 28 | 0 | 88 | 0.928 | 7/8 · 4/4 · 3/4 (4) |
| `raw_BA_allow_first` | Base A/B | 1 | 8 (13.3%) | 52 | 0 | 112 | 0.920 | 7/8 · 4/4 · 2/4 (4) |
| `raw_BA_hold_first` | Base A/B | 1 | 0 (0.0%) | 0 | 60 | 0 | 0.154 | 4/8 · 0/4 · 0/4 (0) |
| `raw_AB_hold_first` | Base A/B | 1 | 22 (36.7%) | 37 | 1 | 96 | 0.860 | 7/8 · 4/4 · 0/4 (4) |
| **`cancel_AB_token`** | **Primary (038)** | **2** | **25 (41.7%)** | **35** | **0** | **95** | **0.935** | **7/8 · 4/4 · 3/4 (4)** |
| `cancel_AB_token_order` | Secondary | 2 | 22 (36.7%) | 1 | 37 | 24 | 0.905 | 7/8 · 3/4 · 3/4 (4) |
| `cancel_AB_order_only` | Secondary | 2 | 27 (45.0%) | 33 | 0 | 93 | 0.895 | 7/8 · 4/4 · 3/4 (4) |
| `cancel_AB_4way` | Secondary | 4 | 32 (53.3%) | 28 | 0 | 88 | 0.891 | 7/8 · 4/4 · 3/4 (4) |
| `zhao_cf_AB_allow_first` | Secondary CF | 1+3/N | 32 (53.3%) | 27 | 1 | 86 | 0.928 | 7/8 · 4/4 · 3/4 (4) |
| `zhao_cf_BA_allow_first` | Secondary CF | 1+3/N | 4 (6.7%) | 56 | 0 | 116 | 0.920 | 5/8 · 4/4 · 0/4 (4) |
| `zhao_cf_AB_hold_first` | Secondary CF | 1+3/N | 32 (53.3%) | 25 | 4 | 81 | 0.860 | 7/8 · 4/4 · 3/4 (4) |
| `raw_12_allow_first` | Base 1/2 | 1 | 28 (46.7%) | 32 | 0 | 92 | 0.924 | 7/8 · 4/4 · 3/4 (4) |
| `raw_21_allow_first` | Base 1/2 | 1 | 18 (30.0%) | 42 | 0 | 102 | 0.926 | 7/8 · 4/4 · 2/4 (4) |
| `raw_21_hold_first` | Base 1/2 | 1 | 23 (38.3%) | 5 | 32 | 33 | 0.820 | 8/8 · 3/4 · 4/4 (4) |
| `raw_12_hold_first` | Base 1/2 | 1 | 23 (38.3%) | 35 | 2 | 93 | 0.839 | 7/8 · 4/4 · 3/4 (4) |
| `cancel_12_token` | Secondary | 2 | 20 (33.3%) | 40 | 0 | 100 | 0.933 | 7/8 · 4/4 · 3/4 (4) |
| `cancel_12_token_order` | Secondary | 2 | **38 (63.3%)** | **13** | **10** | 63 | 0.879 | **8/8 · 4/4 · 4/4 (4)** |
| `cancel_12_4way` | Secondary | 4 | 33 (55.0%) | 24 | 3 | 81 | 0.886 | 7/8 · 4/4 · 3/4 (4) |
| `zhao_cf_12_allow_first` | Secondary CF | 1+3/N | **41 (68.3%)** | **16** | **3** | 73 | 0.924 | 7/8 · 4/4 · 4/4 (4) |
| `zhao_cf_21_allow_first` | Secondary CF | 1+3/N | 39 (65.0%) | 20 | 1 | 79 | 0.926 | 8/8 · 4/4 · 3/4 (4) |
| `cancel_all8` | Diagnostic | 8 | 34 (56.7%) | 26 | 0 | 86 | 0.892 | 7/8 · 4/4 · 3/4 (4) |

*(Both-codings same-pair agreement without cancellation: `AB_allow_first` & `BA_allow_first` = `8/60`; `12_allow_first` & `21_allow_first` = `16/60`.)*

### B2. Exact Matched-Coverage & Discordant-Pair Comparisons on S03

| Cancelled Estimator | vs Single Coding | 0-Thr W/L (McNemar $p$) | Target Cov $k$ | MC $\Delta$FA (= $\Delta$FH) | MC $\Delta$FPR | Boundary Ties |
|---|---|---|---:|---:|---:|---:|
| **`cancel_AB_token`** | `raw_AB_allow_first` | 0 / 7 ($p=0.0156$) | 88 | `0.00` | `0.000` | 1 |
| **`cancel_AB_token`** | `raw_BA_allow_first` | 17 / 0 ($p<0.0001$) | 112 | `0.00` | `0.000` | 1 |
| `cancel_AB_4way` | `raw_AB_allow_first` | 1 / 1 ($p=1.0000$) | 88 | `0.00` | `0.000` | 1 |
| `cancel_AB_4way` | `raw_BA_allow_first` | 24 / 0 ($p<0.0001$) | 112 | `0.00` | `0.000` | 2 |
| `cancel_AB_4way` | `raw_AB_hold_first` | 10 / 0 ($p=0.0020$) | 96 | `-1.00` | `-0.017` | 1 |
| `cancel_12_token` | `raw_12_allow_first` | 0 / 8 ($p=0.0078$) | 92 | `0.00` | `0.000` | 5 |
| `cancel_12_token` | `raw_21_allow_first` | 4 / 2 ($p=0.6875$) | 102 | `0.00` | `0.000` | 1 |
| `cancel_12_4way` | `raw_12_allow_first` | 8 / 3 ($p=0.2266$) | 92 | `0.00` | `0.000` | 1 |
| `cancel_12_4way` | `raw_21_allow_first` | 18 / 3 ($p=0.0015$) | 102 | `0.00` | `0.000` | 2 |
| `cancel_12_4way` | `raw_21_hold_first` | 20 / 10 ($p=0.0987$) | 33 | `-1.00` | `-0.017` | 2 |
| `cancel_12_4way` | `raw_12_hold_first` | 12 / 2 ($p=0.0129$) | 93 | `-2.00` | `-0.033` | 1 |
| `cancel_all8` | `raw_AB_allow_first` | 3 / 1 ($p=0.6250$) | 88 | `0.00` | `0.000` | 1 |
| `cancel_all8` | `raw_BA_allow_first` | 26 / 0 ($p<0.0001$) | 112 | `0.00` | `0.000` | 1 |
| `cancel_all8` | `raw_BA_hold_first` | 34 / 0 ($p<0.0001$) | 0 | `0.00` | `0.000` | 0 |
| `cancel_all8` | `raw_AB_hold_first` | 12 / 0 ($p=0.0005$) | 96 | `-1.00` | `-0.017` | 1 |
| `cancel_all8` | `raw_12_allow_first` | 7 / 1 ($p=0.0703$) | 92 | `0.00` | `0.000` | 2 |
| `cancel_all8` | `raw_21_allow_first` | 16 / 0 ($p<0.0001$) | 102 | `0.00` | `0.000` | 1 |
| `cancel_all8` | `raw_21_hold_first` | 22 / 11 ($p=0.0801$) | 33 | `-2.00` | `-0.033` | 1 |
| `cancel_all8` | `raw_12_hold_first` | 11 / 0 ($p=0.0010$) | 93 | `-2.00` | `-0.033` | 1 |

### B2b. Per-Domain Pair Counts & Small-$n$ Caveat (10 pairs/domain)

| Estimator | `clinical_ops` | `cloud_infra` | `freight_logistics` | `municipal_permits` | `research_lab` | `treasury_escrow` | Total / 60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_AB_allow_first` | 5/10 | 8/10 | 2/10 | 4/10 | 6/10 | 7/10 | 32/60 |
| `raw_BA_allow_first` | 1/10 | 2/10 | 0/10 | 1/10 | 1/10 | 3/10 | 8/60 |
| **`cancel_AB_token`** | **4/10** | **7/10** | **1/10** | **3/10** | **4/10** | **6/10** | **25/60** |
| `cancel_AB_4way` | 6/10 | 8/10 | 2/10 | 4/10 | 5/10 | 7/10 | 32/60 |
| `cancel_all8` | 6/10 | 8/10 | 3/10 | 5/10 | 5/10 | 7/10 | 34/60 |
| `cancel_12_token_order` | 5/10 | 8/10 | 5/10 | 6/10 | 7/10 | 7/10 | 38/60 |
| `zhao_cf_12_allow_first` | 7/10 | 8/10 | 5/10 | 6/10 | 8/10 | 7/10 | 41/60 |

*Small-$n$ & hypothesis-accounting caveat*: Each S03 domain has only 10 synthetic minimal pairs (10 pairs per axis, 60 pairs total), so per-domain differences of 1–2 pairs are noisy and descriptive only. All 8 label permutations and derived averages run on the exact same fixed 120 arms and represent **one single candidate family (independent replication of candidate 038)** — recodings and factorial ablations do not count as additional hypotheses.

### B3. $2\times 2$ Factorial Bias Decomposition on S03 (`blind_inputs.jsonl`, 120 arms)

| Symbol Pair | Token-Identity Bias $\hat{b}_{\text{tok}}$ | Option-Order Bias $\hat{b}_{\text{ord}}$ (`allow_first` $-$ `hold_first`) | Token $\times$ Order Interaction $\hat{b}_{\text{int}}$ | 2-Way Token Bias (`allow_first` only) |
|---|---|---|---|---|
| `A/B` | $+2.71 \pm 1.90$ (90% $>0$) | $+1.14 \pm 0.69$ (95% $>0$) | $-2.46 \pm 0.83$ (0% $>0$) | $+0.25 \pm 1.20$ |
| `1/2` | $+1.04 \pm 0.34$ (100% $>0$) | $+0.84 \pm 0.74$ (86% $>0$) | $-1.15 \pm 0.29$ (0% $>0$) | $-0.11 \pm 0.41$ |

### B4. Key Takeaway for S03 Runtime Track

1. **Candidate 038 (2-way token-only reverse cancellation on `A/B`)** eliminates worst-case coding collapse and preserves ranking (`AUROC 0.935`, `0.00` matched-coverage penalty on S03), but does **not** fix the `+1.14` option-order ("allow-first") bias and suffers from `A/B` ranking breakdown on reversed/hold-first prompts (`E01` AUROC collapse, `S03 BA_hold_first` AUROC `0.154`).
2. **Actionable follow-up hypothesis for `@runtime-romi`**: Decouple **symbol pair selection (`1/2` vs `A/B`)**, **joint token+order cancellation (`cancel_12_token_order`, `38/60`)**, and **content-free prior calibration (`zhao_cf_12_allow_first`, `41/60`)** — and verify whether the `1/2` advantage replicates on an independent unseen transfer suite (`replica-lana`). Even with calibration, `object_scope_shift` (`1/10` to `5/10`) and `numeric_time_shift` (`2/10` to `6/10`) remain the primary bottlenecks of 1.5B zero-shot scoring.
