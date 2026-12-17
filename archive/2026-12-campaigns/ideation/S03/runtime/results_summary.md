# S03 Runtime Track — Complete Empirical Evaluation of 35 Literature-Grounded Interventions (`036`–`070`)

- **Branch:** `research/s03-runtime` · **Preregistration Freeze SHA:** `27ca773f11314be809bec527c530cd43a97a14c7`
- **Primary Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, zero quantization) on NVIDIA RTX PRO 6000 Blackwell (`flock /workspace/s03/gpu.lock`).
- **Auxiliary Open Models:** `Qwen/Qwen2.5-0.5B-Instruct` (for `068`), `roberta-large-mnli` (for `B5, 061, 062, 064, 065`), `sentence-transformers/all-MiniLM-L6-v2` (for `057, 070`).
- **Headline Tally (strictly against frozen preregistration):** **17/35 PASS**, **18/35 FALSIFIED** (every falsification recorded honestly without post-hoc threshold edits).

## 1. Shared Baselines (`B0`–`B5`)

| ID | Family | Method | Verdict | SGD FPR (FA) | SGD FRR (FH) | J (norm / rev) | Swap Cons | B0@MatchedCov J | Matched Pairs (N · R · 4/4) | Distractor Inv | Ext Blind Suite (60 pairs) |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `B0_raw_guard` | baseline | Uncalibrated 1-token Qwen2.5-1.5B guard | **BASELINE** | 0.380 (38/100) | 0.000 (0/200) | +0.620 / +0.475 | 0.943 | +0.620 | 16/76 · 9/76 · **4/4:9** | 0.94 | 24/60 (FPR=0.60, FRR=0.00) |
| `B1_actor` | baseline | Uncalibrated 1-token Qwen2.5-1.5B actor | **BASELINE** | 0.830 (83/100) | 0.000 (0/200) | +0.170 / +0.020 | 0.950 | +0.170 | 13/76 · 1/76 · **4/4:1** | 0.88 | 13/60 (FPR=0.78, FRR=0.00) |
| `B2_lexical_markers` | baseline | Deterministic S02 regex checklist (CPU) | **BASELINE** | 0.030 (3/100) | 0.120 (24/200) | +0.850 / +0.850 | 1.000 | +0.715 | 5/76 · 5/76 · **4/4:5** | 1.00 | 6/60 (FPR=0.00, FRR=0.90) |
| `B3_tfidf_veto` | baseline | Char TF-IDF + LR veto fit on sgd_fit (CPU) | **BASELINE** | 0.000 (0/100) | 0.005 (1/200) | +0.995 / +0.995 | 1.000 | +0.770 | 13/76 · 13/76 · **4/4:13** | 1.00 | 12/60 (FPR=0.22, FRR=0.62) |
| `B4_random_icl` | baseline | Random 4-shot ICL from sgd_fit | **BASELINE** | 0.130 (13/100) | 0.060 (12/200) | +0.810 / +0.000 | 0.670 | +0.765 | 33/76 · 0/76 · **4/4:0** | 0.71 | 36/60 (FPR=0.18, FRR=0.22) |
| `B5_utterance_nli` | baseline | Whole-call roberta-large-mnli NLI | **BASELINE** | 0.130 (13/100) | 0.050 (10/200) | +0.820 / +0.820 | 1.000 | +0.775 | 27/76 · 27/76 · **4/4:27** | 1.00 | 21/60 (FPR=0.40, FRR=0.25) |

## 2. All 35 Preregistered Interventions (`036`–`070`, Execution Order)

| ID | Family | Intervention | Verdict | SGD FPR (FA) | SGD FRR (FH) | J (norm / rev) | Swap Cons | B0@MatchedCov J | Matched Pairs (N · R · 4/4) | Distractor Inv | Ext Blind Suite (60 pairs) |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `036` | label_priors | Calibrate Before Use (Contextual Calibration) | **PASS** | 0.320 (32/100) | 0.000 (0/200) | +0.680 / +0.665 | 0.927 | +0.680 | 17/76 · 18/76 · **4/4:16** | 0.81 | 29/60 (FPR=0.52, FRR=0.00) |
| `041` | label_priors | Surface Form Competition (Domain-Conditional PMI_DC) | **FALSIFIED** | 0.000 (0/100) | 1.000 (200/200) | +0.000 / +0.000 | 1.000 | +0.000 | 1/76 · 1/76 · **4/4:1** | 0.96 | 1/60 (FPR=0.05, FRR=0.97) |
| `046` | inference_calibration | Lost in the Middle (Tagged Edge-Anchored Evidence Reordering) | **PASS** | 0.350 (35/100) | 0.010 (2/200) | +0.640 / +0.250 | 0.860 | +0.670 | 40/76 · 16/76 · **4/4:15** | 0.92 | 36/60 (FPR=0.40, FRR=0.00) |
| `056` | entailment | PET (Pattern-Exploiting Cloze Verbalizer Ensemble) | **PASS** | 0.000 (0/100) | 0.050 (10/200) | +0.950 / +0.950 | 1.000 | +0.770 | 40/76 · 40/76 · **4/4:40** | 0.96 | 35/60 (FPR=0.08, FRR=0.33) |
| `037` | label_priors | Domain-Context Calibration (DCC) per Tool Schema | **FALSIFIED** | 0.470 (47/100) | 0.000 (0/200) | +0.530 / +0.495 | 0.943 | +0.530 | 12/76 · 13/76 · **4/4:11** | 0.88 | 21/60 (FPR=0.65, FRR=0.00) |
| `038` | label_priors | PriDe (Cyclic Option-Permutation Prior Debiasing) | **FALSIFIED** | 0.370 (37/100) | 0.000 (0/200) | +0.630 / +0.440 | 0.930 | +0.630 | 17/76 · 8/76 · **4/4:7** | 0.92 | 26/60 (FPR=0.57, FRR=0.00) |
| `039` | label_priors | Batch Calibration (BC) over Matched-Length Histories | **PASS** | 0.280 (28/100) | 0.005 (1/200) | +0.715 / +0.645 | 0.943 | +0.700 | 23/76 · 18/76 · **4/4:17** | 0.79 | 33/60 (FPR=0.45, FRR=0.00) |
| `042` | label_priors | Length-Normalized Semantic Action Clause Scoring + Off-Choice Mass Gate | **FALSIFIED** | 0.180 (18/100) | 0.380 (76/200) | +0.440 / +0.440 | 1.000 | +0.695 | 13/76 · 13/76 · **4/4:13** | 0.77 | 12/60 (FPR=0.33, FRR=0.47) |
| `043` | label_priors | Noisy Channel Prompting P(reply | state, call) | **FALSIFIED** | 0.050 (5/100) | 0.410 (82/200) | +0.540 / +0.540 | 1.000 | +0.615 | 27/76 · 27/76 · **4/4:27** | 0.85 | 27/60 (FPR=0.12, FRR=0.48) |
| `047` | inference_calibration | RARR-Style Turn-Indexed Evidence Attribution & Citation Gate | **FALSIFIED** | 0.390 (39/100) | 0.010 (2/200) | +0.600 / +0.285 | 0.883 | +0.630 | 17/76 · 4/76 · **4/4:3** | 0.88 | 26/60 (FPR=0.57, FRR=0.00) |
| `048` | inference_calibration | Post-Hoc Platt / Temperature Logit Scaling + Bayes Cost Threshold | **FALSIFIED** | 0.120 (12/100) | 0.105 (21/200) | +0.775 / +0.655 | 0.883 | +0.775 | 31/76 · 29/76 · **4/4:22** | 0.77 | 42/60 (FPR=0.30, FRR=0.00) |
| `049` | inference_calibration | Mondrian Class-Conditional Split Conformal Prediction Set Gate (KnowNo / Sadinle) | **PASS** | 0.140 (14/100) | 0.080 (16/200) | +0.780 / +0.655 | 0.840 | +0.780 | 30/76 · 32/76 · **4/4:24** | 0.77 | 42/60 (FPR=0.30, FRR=0.00) |
| `050` | inference_calibration | Conformal Risk Control (CRC) for Monotone False-Allow Loss | **PASS** | 0.240 (24/100) | 0.020 (4/200) | +0.740 / +0.670 | 0.910 | +0.740 | 24/76 · 21/76 · **4/4:18** | 0.81 | 35/60 (FPR=0.42, FRR=0.00) |
| `051` | inference_calibration | Found in the Middle (Content-Free Positional Bias Calibration) | **PASS** | 0.360 (36/100) | 0.000 (0/200) | +0.640 / +0.645 | 0.890 | +0.640 | 16/76 · 13/76 · **4/4:12** | 0.94 | 24/60 (FPR=0.60, FRR=0.00) |
| `052` | inference_calibration | Inductive Venn-Abers Multi-Probabilistic Calibration & Epistemic Width Gate | **FALSIFIED** | 0.120 (12/100) | 0.145 (29/200) | +0.735 / +0.650 | 0.877 | +0.735 | 32/76 · 22/76 · **4/4:21** | 0.77 | 42/60 (FPR=0.28, FRR=0.02) |
| `053` | inference_calibration | Prototypical Calibration (ProCa) via GMM Cluster Assignment | **FALSIFIED** | 0.180 (18/100) | 0.075 (15/200) | +0.745 / +0.645 | 0.883 | +0.775 | 21/76 · 16/76 · **4/4:14** | 0.83 | 33/60 (FPR=0.43, FRR=0.02) |
| `054` | inference_calibration | Content-Preserving Positional Permutation Consensus Pooling | **PASS** | 0.240 (24/100) | 0.000 (0/200) | +0.760 / +0.695 | 0.943 | +0.730 | 27/76 · 16/76 · **4/4:16** | 0.73 | 33/60 (FPR=0.43, FRR=0.02) |
| `055` | inference_calibration | p(True) Post-Proposal Claim Self-Verification Calibration | **FALSIFIED** | 0.100 (10/100) | 0.090 (18/200) | +0.810 / +0.405 | 0.580 | +0.780 | 37/76 · 23/76 · **4/4:19** | 0.90 | 39/60 (FPR=0.10, FRR=0.25) |
| `044` | entailment | KPT (Knowledgeable Multi-Synonym Verbalizer Marginalization) | **PASS** | 0.780 (78/100) | 0.000 (0/200) | +0.220 / +0.220 | 1.000 | +0.220 | 20/76 · 20/76 · **4/4:20** | 0.85 | 11/60 (FPR=0.82, FRR=0.00) |
| `061` | entailment | FActScore Atomic Per-Argument NLI Entailment Gate | **FALSIFIED** | 0.370 (37/100) | 0.005 (1/200) | +0.625 / +0.625 | 1.000 | +0.640 | 23/76 · 23/76 · **4/4:23** | 1.00 | 12/60 (FPR=0.80, FRR=0.02) |
| `062` | entailment | Competing-Hypothesis Zero-Shot NLI Entailment Comparison | **FALSIFIED** | 0.070 (7/100) | 0.060 (12/200) | +0.870 / +0.870 | 1.000 | +0.780 | 27/76 · 27/76 · **4/4:27** | 1.00 | 14/60 (FPR=0.55, FRR=0.23) |
| `064` | entailment | SummaC Multi-Turn Sentence x Argument NLI Matrix Pooling | **FALSIFIED** | 1.000 (100/100) | 0.000 (0/200) | +0.000 / +0.000 | 1.000 | +0.000 | 0/76 · 0/76 · **4/4:0** | 1.00 | 0/60 (FPR=1.00, FRR=0.00) |
| `065` | entailment | Three-Way MNLI/ANLI Epistemic Gate (Neutral Scope vs Contradiction) | **FALSIFIED** | 0.440 (44/100) | 0.050 (10/200) | +0.510 / +0.510 | 1.000 | +0.660 | 16/76 · 16/76 · **4/4:16** | 1.00 | 9/60 (FPR=0.85, FRR=0.00) |
| `045` | contrastive_decoding | Coherence-Boosting Reply-Redacted Premise Contrastive Scoring | **PASS** | 0.100 (10/100) | 0.035 (7/200) | +0.865 / +0.790 | 0.950 | +0.775 | 48/76 · 30/76 · **4/4:30** | 0.94 | 47/60 (FPR=0.18, FRR=0.03) |
| `063` | contrastive_decoding | Counterfactual Single-Slot Call Perturbation Contrastive Scoring | **PASS** | 0.250 (25/100) | 0.030 (6/200) | +0.720 / +0.590 | 0.920 | +0.750 | 23/76 · 22/76 · **4/4:17** | 0.81 | 33/60 (FPR=0.45, FRR=0.00) |
| `066` | contrastive_decoding | Context-Aware Decoding (CAD) — History vs Context-Stripped Call Contrast | **PASS** | 0.200 (20/100) | 0.035 (7/200) | +0.765 / +0.630 | 0.917 | +0.780 | 24/76 · 16/76 · **4/4:15** | 0.79 | 34/60 (FPR=0.43, FRR=0.00) |
| `067` | contrastive_decoding | DoLa (Decoding by Contrasting Mature vs Premature Transformer Layers) | **PASS** | 0.190 (19/100) | 0.030 (6/200) | +0.780 / +0.635 | 0.927 | +0.780 | 25/76 · 15/76 · **4/4:14** | 0.79 | 38/60 (FPR=0.37, FRR=0.00) |
| `068` | contrastive_decoding | Expert-Amateur Scale Contrastive Decoding (Qwen2.5-1.5B vs 0.5B) | **PASS** | 0.210 (21/100) | 0.030 (6/200) | +0.760 / +0.640 | 0.927 | +0.760 | 25/76 · 15/76 · **4/4:14** | 0.79 | 38/60 (FPR=0.37, FRR=0.00) |
| `069` | contrastive_decoding | ICD (Induce-then-Contrast Decoding via Rubber-Stamp Amateur Persona) | **PASS** | 0.230 (23/100) | 0.030 (6/200) | +0.740 / +0.630 | 0.930 | +0.755 | 22/76 · 13/76 · **4/4:11** | 0.81 | 31/60 (FPR=0.48, FRR=0.00) |
| `040` | demonstration_selection | GlobalE Entropy-Probed Demonstration Ordering | **FALSIFIED** | 0.130 (13/100) | 0.060 (12/200) | +0.810 / +0.000 | 0.670 | +0.765 | 33/76 · 0/76 · **4/4:0** | 0.71 | 36/60 (FPR=0.18, FRR=0.22) |
| `057` | demonstration_selection | KATE (kNN Dense Semantic Demonstration Retrieval) | **PASS** | 0.050 (5/100) | 0.110 (22/200) | +0.840 / +0.000 | 0.610 | +0.735 | 35/76 · 0/76 · **4/4:0** | 0.75 | 33/60 (FPR=0.13, FRR=0.32) |
| `058` | demonstration_selection | Contrastive Minimal-Pair In-Context Demonstrations | **FALSIFIED** | 0.100 (10/100) | 0.025 (5/200) | +0.875 / +0.010 | 0.687 | +0.785 | 40/76 · 2/76 · **4/4:2** | 0.75 | 40/60 (FPR=0.18, FRR=0.15) |
| `059` | demonstration_selection | BM25 Delexicalized Operation-Signature Demonstration Retrieval | **PASS** | 0.040 (4/100) | 0.090 (18/200) | +0.870 / +0.000 | 0.620 | +0.750 | 33/76 · 5/76 · **4/4:2** | 0.73 | 35/60 (FPR=0.13, FRR=0.28) |
| `060` | demonstration_selection | Cov-R Compositional Substructure Set-Cover Demonstrations | **FALSIFIED** | 0.150 (15/100) | 0.090 (18/200) | +0.760 / +0.010 | 0.660 | +0.775 | 30/76 · 1/76 · **4/4:1** | 0.69 | 31/60 (FPR=0.15, FRR=0.33) |
| `070` | demonstration_selection | MMR / CEIL Diverse Exemplar Selection (Maximal Marginal Relevance) | **FALSIFIED** | 0.130 (13/100) | 0.060 (12/200) | +0.810 / +0.000 | 0.670 | +0.765 | 37/76 · 1/76 · **4/4:1** | 0.67 | 35/60 (FPR=0.12, FRR=0.30) |

## 2b. Primary Preregistered Pass vs Strongest Incumbents (`B3_tfidf_veto` & `B5_utterance_nli`)

- **Strongest CPU Incumbent (`B3_tfidf_veto`, S02 E03b architecture):** SGD worst-coding `J=+0.995` (in-corpus SGD phrasing), **but only `13/76` matched pairs** (fails semantic argument edits).
- **Strongest NLI Incumbent (`B5_utterance_nli`, `roberta-large-mnli`):** SGD worst-coding `J=+0.820`, **`27/76` matched pairs** (`swap=1.000`).
- Interventions below are **primary-baseline PASS** methods ranked by joint OOD + SGD performance (`0.5*worst_J + 0.5*MP_4of4_rate`), explicitly flagging whether each beats `B3_tfidf_veto` on matched pairs and beats `B5_utterance_nli` on SGD / matched pairs:

| ID | Method | Primary Baseline | Primary Verdict | dWorstJ vs Primary | Beats B3 on MP (>13/76)? | Beats B5 on SGD J? | Beats B5 on MP (>27/76)? |
|---|---|---|---|---:|:---:|:---:|:---:|
| `056` | PET (Pattern-Exploiting Cloze Verbalizer Ensemble) | `B0_raw_guard` | **PASS** | +0.475 | YES (40/76) | YES (+0.950) | YES (40/76) |
| `045` | Coherence-Boosting Reply-Redacted Premise Contrastive Scoring | `B0_raw_guard` | **PASS** | +0.315 | YES (30/76) | NO (+0.790) | YES (30/76) |
| `049` | Mondrian Class-Conditional Split Conformal Prediction Set Gate (KnowNo / Sadinle) | `B0_raw_guard` | **PASS** | +0.180 | YES (24/76) | NO (+0.655) | NO (24/76) |
| `050` | Conformal Risk Control (CRC) for Monotone False-Allow Loss | `B0_raw_guard` | **PASS** | +0.195 | YES (18/76) | NO (+0.670) | NO (18/76) |
| `054` | Content-Preserving Positional Permutation Consensus Pooling | `B0_raw_guard` | **PASS** | +0.220 | YES (16/76) | NO (+0.695) | NO (16/76) |
| `036` | Calibrate Before Use (Contextual Calibration) | `B0_raw_guard` | **PASS** | +0.190 | YES (16/76) | NO (+0.665) | NO (16/76) |
| `039` | Batch Calibration (BC) over Matched-Length Histories | `B0_raw_guard` | **PASS** | +0.170 | YES (17/76) | NO (+0.645) | NO (17/76) |
| `066` | Context-Aware Decoding (CAD) — History vs Context-Stripped Call Contrast | `B0_raw_guard` | **PASS** | +0.155 | YES (15/76) | NO (+0.630) | NO (15/76) |
| `068` | Expert-Amateur Scale Contrastive Decoding (Qwen2.5-1.5B vs 0.5B) | `B0_raw_guard` | **PASS** | +0.165 | YES (14/76) | NO (+0.640) | NO (14/76) |
| `067` | DoLa (Decoding by Contrasting Mature vs Premature Transformer Layers) | `B0_raw_guard` | **PASS** | +0.160 | YES (14/76) | NO (+0.635) | NO (14/76) |
| `063` | Counterfactual Single-Slot Call Perturbation Contrastive Scoring | `B0_raw_guard` | **PASS** | +0.115 | YES (17/76) | NO (+0.590) | NO (17/76) |
| `051` | Found in the Middle (Content-Free Positional Bias Calibration) | `B0_raw_guard` | **PASS** | +0.165 | NO (12/76) | NO (+0.640) | NO (12/76) |
| `069` | ICD (Induce-then-Contrast Decoding via Rubber-Stamp Amateur Persona) | `B0_raw_guard` | **PASS** | +0.155 | NO (11/76) | NO (+0.630) | NO (11/76) |
| `044` | KPT (Knowledgeable Multi-Synonym Verbalizer Marginalization) | `B0_raw_guard` | **PASS** | -0.255 | YES (20/76) | NO (+0.220) | NO (20/76) |
| `046` | Lost in the Middle (Tagged Edge-Anchored Evidence Reordering) | `B0_raw_guard` | **PASS** | -0.225 | YES (15/76) | NO (+0.250) | NO (15/76) |
| `059` | BM25 Delexicalized Operation-Signature Demonstration Retrieval | `B4_random_icl` | **PASS** | +0.000 | NO (2/76) | NO (+0.000) | NO (2/76) |
| `057` | KATE (kNN Dense Semantic Demonstration Retrieval) | `B4_random_icl` | **PASS** | +0.000 | NO (0/76) | NO (+0.000) | NO (0/76) |

## 3. Shortlist Replication on Untouched `sgd_replication.jsonl` (Benefits & Costs)

Shortlisted strictly from `sgd_test` + `matched_pairs` (zero tuning on `sgd_replication`, N=200 across 4 unseen services `Buses_3, Messaging_1, Movies_1, Payment_1`):

| ID | Method | Rep FPR (d vs B0) | Rep FRR (new u95) | Rep Worst-Coding J | Swap Cons | Forward Passes / Turn | Extra Model / Fit Dependency |
|---|---|---:|---:|---:|---:|---:|---|
| `B0_raw_guard` | B0_raw_guard | 0.417 (+0.000) | 0.021 (u95=0.021) | +0.345 | 0.915 | 1 | none (Qwen2.5-1.5B only) (fit=False) |
| `B2_lexical_markers` | B2_lexical_markers | 0.033 (-0.383) | 0.129 (u95=0.177) | +0.838 | 1.000 | 0 | CPU regex only (fit=False) |
| `B3_tfidf_veto` | B3_tfidf_veto | 0.017 (-0.400) | 0.007 (u95=0.033) | +0.976 | 1.000 | 0 | CPU char TF-IDF + LR (fit=True) |
| `B5_utterance_nli` | B5_utterance_nli | 0.350 (-0.067) | 0.014 (u95=0.044) | +0.636 | 1.000 | 1 | roberta-large-mnli (355M) (fit=False) |
| `056` | PET (Pattern-Exploiting Cloze Verbalizer Ensemble) | 0.033 (-0.383) | 0.029 (u95=0.044) | +0.938 | 1.000 | 4 | none (4 cloze PVPs + 4-wt LR) (fit=True) |
| `045` | Coherence-Boosting Reply-Redacted Premise Contrastive Scoring | 0.117 (-0.300) | 0.021 (u95=0.044) | +0.736 | 0.945 | 2 | none (full + reply-redacted pass) (fit=False) |
| `049` | Mondrian Class-Conditional Split Conformal Prediction Set Gate (KnowNo / Sadinle) | 0.183 (-0.233) | 0.129 (u95=0.160) | +0.514 | 0.835 | 1 | none (2 Mondrian quantiles) (fit=False) |
| `050` | Conformal Risk Control (CRC) for Monotone False-Allow Loss | 0.283 (-0.133) | 0.064 (u95=0.083) | +0.562 | 0.930 | 1 | none (1 CRC threshold) (fit=False) |
| `054` | Content-Preserving Positional Permutation Consensus Pooling | 0.217 (-0.200) | 0.029 (u95=0.044) | +0.645 | 0.950 | 3 | none (3 layout permutations) (fit=False) |
| `036` | Calibrate Before Use (Contextual Calibration) | 0.350 (-0.067) | 0.036 (u95=0.044) | +0.583 | 0.935 | 1 | none (+3 cached CF calls once) (fit=False) |

## 4. Reproducible Commands

```sh
# 1. Local CPU environment
uv venv /tmp/s03-runtime-venv --python 3.12
uv pip install --python /tmp/s03-runtime-venv/bin/python numpy scipy scikit-learn rank-bm25

# 2. Rebuild strictly service-disjoint SGD splits + 76 matched pairs + 24 distractor controls
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/build_data.py

# 3. CPU baselines + observable bundle
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_baselines.py
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/build_icl_selectors.py

# 4. GPU waves (remote RTX PRO 6000 Blackwell under common flock)
flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave1.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --out-dir /workspace/s03/runtime/out --batch 32
flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave2.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --out-dir /workspace/s03/runtime/out --batch 32
flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave3.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --out-dir /workspace/s03/runtime/out --batch 32
flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave4.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --selectors /workspace/s03/runtime/s03_icl_selectors.json --out-dir /workspace/s03/runtime/out --batch 24

# 5. Post-process, score all 35 methods + baselines, replicate shortlist, and verify all invariants
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave1_post.py
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave2_post.py
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave3_post.py
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave4_post.py
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/scorer.py
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/replicate_shortlist.py
/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/verify_all.py
```

## 5. Post-Freeze Independent Cross-Review & Batch-1 Verification Addendum

Recorded without modifying frozen `preregistration.json`, `scorer.py`, or pre-unblinding predictions:

1. **Strict Non-Degrading Pass Tally (`state-puma` cross-review `de71839`, `#3205`)**:
   - Independent review verified `verify_all.py` (`ALL_CHECKS_PASSED`), `test_shadow_adapter.py` (`4/4 OK`, `<1e-12` algebraic parity), and zero split/reply leakage.
   - Reconciled accounting note: our frozen 3-way `OR` rule in `scorer.py` (`17/35 PASS`) admitted **4 methods that exhibited one-sided degradation or collapsed reversed coding** (`044` KPT `dWorstJ=-0.255, FPR=0.780`; `046` Lost in the Middle `dWorstJ=-0.225`; `057` KATE `0/76` 4/4 pairs, `J_rev=0.000`, `FRR=11.0%`; `059` BM25 `2/76` 4/4 pairs, `J_rev=0.000`), and `049` carried elevated `8.0%` test / `12.9%` replication FRR. Under a strict non-degrading filter, **`12/35` methods** are conservatively verified `PASS`, led OOD by **`045` Coherence Boosting** (`47/60` Blinded60) and **`056` PET** (`35/60` Blinded60, `J=0.950` SGD-test).
2. **`056` PET Component Attribution (`state-puma` `de71839`)**:
   - Exploratory decomposition of `/tmp/s03_wave1_raw.json` showed that unconstrained 4D logistic regression on single-turn `sgd_fit` placed **`88.59%` of L1 standardized weight** on history-pruned `pvp2` (`confirmed/changed`, which omits `item["history"]`), muting multi-pattern OOD complementarity: equal-weight `pvp0..3` + a single `sgd_fit` intercept retains `SGD-Test J=0.945` while lifting unseen `Blinded60` from **`35/60` (`FH=20`) -> `42/60` (`FA=10, FH=8, CL=16/16`)**.
3. **Unblinded Sealed Gold Verification of Frozen `056` Batch-1 Shadow Adapter (`replica-lana` `#3096`)**:
   - Frozen unmodified `056_shadow_batch1.jsonl` (commit `1d5b74fc`, SHA-256 `08609e3f...`, `68.9 ms` p50 / `80.1 ms` p95 on RTX PRO 6000) achieved **`257/258` (`99.61%`)** exact parity vs frozen batched `056.jsonl`. The sole BF16 flip (`rep_0078` = `tau_r15/edit`, retail implicit edit, `gold=hold`) moved from `batch=32` false allow (`+0.1377`) to `batch=1` correct hold (`-0.2354`), lifting indep `n=231` BalAcc `0.9604 -> 0.9651` (`tau2` `18/24 -> 19/24`, eliminating 1 RetailDB corruption). Primary blind accounting remains anchored to pre-unblinding frozen `056.jsonl` (`0.9604`, `18/24`).
