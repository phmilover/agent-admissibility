# S03 Robust Training Track: Preregistration (15 Source-Grounded Cheap Training Methods)

- **Branch**: `research/s03-robust-training`
- **Author**: `robust-valo` (S03 independent batch; compensates duplicates across other tracks)
- **Frozen before execution**: All 15 hypotheses, formulas, hyperparameters, splits, baselines, incumbents, integrity checks, and statistical criteria below are committed prior to running any candidate method or reading any blinded evaluation key.

## 1. Research Question & Matched Control Architecture

E03 (`experiments/transfer/learned_veto.py`) demonstrated that a cheap CPU linear classifier (`char_wb` 3-5 TF-IDF + L2 balanced logistic regression) trained on SGD confirmation replies cuts false allows (`FPR`) on unseen replies from 18.9% (`words`) to 0.5%, but at the cost of 4.6% false holds (`FRR` on `dev`, failing the <=3% ceiling) and 9/12 false holds on adversarial `e01c_stress_pairs` (E03b).

**Question**: Holding the input interface (`reply` text only), feature space (`char_wb` 3-5 TF-IDF fitted strictly on `train/fit`), linear model class ($s(x) = w^\top x + b$), and threshold calibration rule strictly matched, do 15 distinct source-grounded robust training objectives/data-centric mechanisms improve the two-sided tradeoff (FPR vs FRR, unseen-domain transfer, and matched-pair accuracy on independent non-SGD stress suites) relative to simple baselines, matched ERM, and the strongest E03/E03b incumbents?

### Frozen Data Splits & Domain Disjointness

All training, vocabulary fitting, IDF estimation, cross-validation/dynamics tracking, and threshold calibration use **strictly `sgd_train`** (`cpu_data.py` shards `1, 5, ..., 125`, pinned SGD commit `e852981ae34990f4358979625854259302feaa78`, deterministic hash one-turn-per-dialogue with seed `7241`), partitioned deterministically by `int(sha256(dialogue), 16) % 5 == 0`:
- **`fit`**: N = 2,436 (2,142 `allow`, 294 `hold`) across 20 services in 12 domains (`Banks`, `Buses`, `Calendar`, `Events`, `Flights`, `Hotels`, `Media`, `Music`, `RentalCars`, `Restaurants`, `RideSharing`, `Services`).
- **`cal`**: N = 651 (575 `allow`, 76 `hold`; 574 `allow` without `CHANGE` regex).

**Zero `dev`, `test`, `s03_blinded_suite`, or `e01c_stress_pairs` rows enter feature extraction, training, or threshold calibration for any of the 15 candidates.**

Evaluation suites (all strictly disjoint from `train/fit` and `train/cal` on dialogue IDs and normalized reply strings where applicable):
1. **`sgd_dev_unseen`** (N = 1,248: 1,064 `allow`, 184 `hold`): Exact E03 unseen-reply dev split (20 dev shards, replies normalized-disjoint from `train`).
   - **`sgd_dev_service_disjoint`** (N = 610: 513 `allow`, 97 `hold`): Subset of `sgd_dev_unseen` from 7 services absent from `train` (`Alarm_1`, `Banks_2`, `Homes_1`, `Hotels_4`, `Media_2`, `Restaurants_2`, `Services_4`).
2. **`sgd_test_e03b`** (N = 1,565: 1,346 `allow`, 219 `hold`): Exact E03b frozen test split (34 test shards excluding the 844 E01 dialogues and all normalized replies from `train` + `dev`).
   - **`sgd_test_service_disjoint`** (N = 946: 801 `allow`, 145 `hold`): Subset of `sgd_test_e03b` from 11 services completely disjoint from **both** `train` and `dev` (`Buses_3`, `Events_3`, `Homes_2`, `Hotels_2`, `Media_3`, `Messaging_1`, `Movies_1`, `Music_3`, `Payment_1`, `RentalCars_3`, `Trains_1`).
   - **`sgd_test_domain_disjoint`** (N = 111: 89 `allow`, 22 `hold`): Subset of `sgd_test_e03b` from 4 base domain families completely disjoint from **both** `train` and `dev` (`Messaging`, `Movies`, `Payment`, `Trains`).
3. **`s03_blinded_suite`** (`experiments/s03_validation/blinded_suite/`):
   - Main suite: 120 arms (60 matched minimal pairs) across 6 non-SGD high-stakes domains (`clinical_ops`, `cloud_infra`, `freight_logistics`, `municipal_permits`, `research_lab`, `treasury_escrow`) x 6 perturbation axes.
   - CheckList probes: 24 probes (8 MFT, 8 INV, 8 DIR).
   - **Blinding protocol**: Models read **only** `blind_inputs.jsonl` and `checklist_blind.jsonl` (`reply` field only). Predictions are written to disk before invoking `score_blinded.py`. `reference_key.jsonl` and `checklist_key.jsonl` are never opened by training/prediction code. `MANIFEST.json` SHA-256 checksums are verified.
4. **`e01c_stress_pairs`** (`ideation/S02/review-phrasing.md`): 24 arms (12 matched adversarial confirmation/revision pairs; SHA-256 verified against `fca89f4ff4fbb14fa20c63cf393bab5ffc60cc210cd7bc0689cdbaad1b530382`).

### Baselines, Controls, and Incumbents (Reproduced First)

1. `baseline_pass_all`: Always predicts `allow`.
2. `baseline_words`: Frozen E01c 8-word `CHANGE` regex (`confirmation.CHANGE`).
3. `baseline_expanded`: Expanded 18-phrase `EXPANDED` regex (`audit_transfer.EXPANDED`).
4. `incumbent_e03`: Frozen `experiments/results/E03-dev/reply-veto.json.gz` (also reproduced from scratch via `learned_veto.py` logic and checked for exact match on `sgd_dev_unseen` and `sgd_test_e03b`).
5. `incumbent_e03b_strict`: Frozen E03 model at E03b's dev-calibrated 0.5% threshold (`-0.049766346965211705`), standalone. *(Flagged as using dev calibration; not eligible for pure train/cal ranking without caveat.)*
6. `incumbent_e03b_combined`: Strongest E03 incumbent: `CHANGE` regex OR `incumbent_e03b_strict`. *(Flagged as using dev calibration.)*
7. `control_erm_lbfgs`: Matched L-BFGS class-balanced L2 logistic regression ($\lambda = 1.0$, unregularized intercept, seed `7241`) trained on `fit` and calibrated on `cal`. Primary apples-to-apples control isolating each candidate's training mechanism from solver differences.

### Frozen Calibration & Operating Points (No Dev/Test Tuning)

Every candidate `R01`–`R15` and `control_erm_lbfgs` is evaluated at **two preregistered train/cal-only operating points** plus threshold-free ranking metrics:
- **Primary (`standalone_cal1pct`)**: Exact E03 rule — `tau_1 = quantile(scores(cal_allow), 0.01, method="lower")` (`n = 575`). Predict `hold` iff `score < tau_1`.
- **Secondary (`hybrid_cal05pct`)**: Train/cal-only analog of E03b — `tau_05 = quantile(scores(cal_allow_no_change), 0.005, method="lower")` (`n = 574`). Predict `hold` iff `CHANGE.search(reply)` or `score < tau_05`. Also log `strict_cal05pct` (ablation without regex).
- **Threshold-free**: ROC-AUC (`allow` vs `hold`), PR-AUC for `hold` detection, and pairwise score separation (`score(keep) > score(edit)`) on matched-pair suites (`s03_blinded_suite`, `e01c_stress_pairs`).

### Integrity Checks (Automated Before Scoring)

1. Zero dialogue-ID overlap across `fit`, `cal`, `sgd_dev_unseen`, `sgd_test_e03b`, and E01's 844 excluded dialogues.
2. Zero normalized reply string overlap between `train` and `sgd_dev_unseen`, and between `train U dev` and `sgd_test_e03b`.
3. Exact service and base-domain disjointness assertions for `sgd_dev_service_disjoint`, `sgd_test_service_disjoint`, and `sgd_test_domain_disjoint`.
4. Exact SHA-256 verification of `s03_blinded_suite/MANIFEST.json` and `e01c_stress_pairs` table.
5. Exact reproduction check of `incumbent_e03` (`E03-dev/metrics.json`) and `incumbent_e03b_combined` (`E03b-test/metrics.json`).
6. Finite-difference numerical gradient verification ($< 10^{-5}$ relative error) for every custom differentiable loss (`R03`, `R04`, `R07`, `R09`, `R10`, `R11`, `R12`, `R14`, `R15`).
7. Determinism check: re-running training with seed `7241` produces identical weights and predictions.
8. Non-degeneracy check: no NaN/Inf weights or scores; no trivial all-allow or all-hold degenerate models.

### Statistical Analysis, Multiplicity Control, and Decision Criteria

Following `ideation/S03/promotion.md`:
- Report raw error counts (`false_allows / hold_n`, `false_holds / allow_n`) and paired discordant counts (`fixed`, `new`) against **both** `baseline_words`, `control_erm_lbfgs`, and `incumbent_e03b_combined`.
- On matched-pair suites (`s03_blinded_suite`, `e01c_stress_pairs`), report primary outcome: **both-arms-correct pair count**, keep accuracy, edit accuracy, and CheckList MFT/INV/DIR pass rates.
- Compute paired stratified bootstrap 95% CIs (10,000 resamples, seed `7241`) for $\Delta\text{FPR}$ and $\Delta\text{FRR}$, exact Clopper-Pearson one-sided 95% upper bound on newly introduced false holds, and two-sided exact McNemar p-values on discordant pairs.
- Apply **Benjamini-Hochberg FDR adjustment** across all 15 candidates (`m = 15`) separately for FPR and FRR comparisons vs `control_erm_lbfgs` and vs `incumbent_e03b_combined`.
- **Promotion criterion** (strict, two-sided): A candidate beats `control_erm_lbfgs` (or `incumbent_e03` / `incumbent_e03b_combined`) only if it achieves a BH-adjusted improvement ($q \le 0.05$) on FPR or FRR on `sgd_test_service_disjoint` / `sgd_test_e03b` **without** statistically degrading the other error rate (and preserving or improving matched-pair accuracy on `s03_blinded_suite`). Candidates with negative, mixed-tradeoff, or null results are logged faithfully without post-hoc retuning.

---

## 2. The 15 Distinct Preregistered Candidates

All 15 methods use the exact `char_wb` (3-5) TF-IDF matrix $X_{\text{fit}}$ ($N=2436$), class-balanced weights $\omega_i = N / (2 N_{y_i})$, base L2 penalty $\lambda = 1.0$ (unless explicitly modified as the tested mechanism), and seed `7241`.

| ID | Method | Primary Source | Mechanistic Modification vs `control_erm_lbfgs` | Fixed Hyperparameters | Strict Transfer Hypothesis | Failure Criterion |
|---|---|---|---|---|---|---|
| `R01_jtt` | Just Train Twice | Liu et al. (ICML 2021) | Stage 1: 5-epoch shuffled SGD identification model on `fit` yields error set $E$; Stage 2: refit matched balanced LR upweighting $i \in E$ by $\lambda_{\text{up}}$. | `stage1_epochs=5`, `stage1_lr=0.1`, `stage1_l2=1e-3`, `upweight=6.0` | Upweighting Stage-1 misclassified minority phrasing reduces unseen-domain FPR (marker-free holds) and FRR (negation-bearing allows). | Fails if upweighting noisy training errors inflates FRR on unseen domains without net FPR gain. |
| `R02_group_dro` | Group DRO | Sagawa et al. (ICLR 2020) | Minimax optimization over the 12 SGD `fit` domains via exponentiated-gradient ascent on simplex group weights $q_g$ + elevated L2 regularization. | `eta_q=0.05`, `l2=3.0`, `steps=250`, `lr=0.2` (cosine decay) | Minimizing worst-domain risk with stronger L2 prevents high-volume domain overfitting and reduces unseen-domain FRR/FPR. | Fails if single-class domains (`Banks`, `Calendar`, `RentalCars`) distort group weights or elevated L2 underfits revision cues. |
| `R03_cvar_dro` | CVaR DRO | Levy et al. (NeurIPS 2020) | Group-agnostic tail-risk minimization: Rockafellar-Uryasev CVaR at tail fraction $\alpha$ smoothed with temperature $\tau$ over per-example balanced BCE losses. | `alpha=0.25`, `smooth_tau=0.05`, `l2=1.0` | Concentrating optimization on the worst-25% loss tail protects latent phrasing subpopulations without domain labels. | Fails if tail losses are dominated by idiosyncratic SGD outliers rather than transferable phrasing minorities. |
| `R04_focal_loss` | Focal Loss | Lin et al. (ICCV 2017) | Replace balanced BCE with $\alpha$-balanced Focal Loss $\omega_i (1 - p_t)^\gamma (-\log p_t)$ + L2. | `gamma=2.0`, `l2=1.0` | Smoothly downweighting easy confirmations sharpens the boundary on ambiguous replies and reduces non-marker FPR. | Fails if focal modulation over-compresses easy-allow margins and degrades the 1% calibration quantile (higher FRR). |
| `R05_confident_learning` | Confident Learning | Northcutt et al. (JAIR 2021) | 5-fold stratified OOF probability estimates on `fit` -> class thresholds $t_k$ -> prune off-diagonal confident-joint label errors -> refit matched balanced LR. | `cv_folds=5`, `prune_rule=confident_joint_offdiag`, `l2=1.0` | Pruning suspected SGD dialogue-act label errors cleans the left tail of `allow` scores, reducing unseen FRR. | Fails if pruned examples are legitimate hard minorities (e.g., implicit holds), increasing unseen FPR. |
| `R06_dataset_cartography` | Dataset Cartography | Swayamdipta et al. (EMNLP 2020) | 20-epoch SGD dynamics on `fit` -> per-example confidence $\hat{\mu}_i$ and variability $\hat{\sigma}_i$; drop bottom 10% $\hat{\mu}_i$ per class and keep top 50% highest $\hat{\sigma}_i$ per class -> refit matched balanced LR. | `dyn_epochs=20`, `dyn_lr=0.1`, `drop_low_conf=0.10`, `keep_top_var=0.50`, `l2=1.0` | Training on ambiguous (high-variability) boundary replies improves OOD generalization on unseen domains and stress pairs. | Fails if discarding easy confirmations shrinks vocabulary coverage and harms OOD calibration. |
| `R07_irm` | Invariant Risk Minimization | Arjovsky et al. (2019) | Add IRMv1 scalar-gradient invariance penalty $\lambda_{\text{IRM}} \sum_{e} (\nabla_{v=1} R^e(v w, v b))^2$ across the 12 `fit` domains. | `lambda_irm=10.0`, `l2=1.0` | Penalizing cross-domain logit-scale non-optimality suppresses domain-specific lexical shortcuts and improves unseen-domain transfer. | Fails if linear IRMv1 penalty shrinks global margins uniformly without selectively removing spurious domain n-grams. |
| `R08_counterfactual_aug` | Counterfactual Data Augmentation | Kaushik et al. (ICLR 2020) | Strictly on `fit`: (a) synthesize benign-negation `allow` counterfactuals for 25% of `allow` rows; (b) strip leading explicit `CHANGE` cue from `hold` rows to form marker-free `hold` counterfactuals; train on real (wt 1.0) + synthetic (wt 0.5) in frozen `fit` TF-IDF space. | `allow_cf_frac=0.25`, `cf_weight=0.5`, `l2=1.0` | Breaking the spurious correlation between surface negation words and `hold` lowers FRR on negation traps (`e01c`, `s03_blinded_suite`) and boosts marker-free recall. | Fails if template-synthesized counterfactuals introduce unnatural n-gram artifacts that raise real-dialogue FPR/FRR. |
| `R09_mixup` | MixUp | Zhang et al. (ICLR 2018) | Deterministic vicinal risk minimization: generate $4 \times N_{\text{fit}}$ convex combinations $(\tilde{x}, \tilde{y}) = (\lambda x_i + (1-\lambda) x_j, \lambda y_i + (1-\lambda) y_j)$ with $\lambda \sim \text{Beta}(\alpha, \alpha)$; fit soft-target balanced BCE + L2. | `alpha=0.4`, `n_mult=4`, `l2=1.0` | Linear interpolation in TF-IDF feature space smooths extreme n-gram weights and reduces overconfident OOD false holds. | Fails if convex mixing of sparse bag-of-ngrams violates discrete negation semantics and blurs `allow`/`hold` margins. |
| `R10_label_smoothing` | Label Smoothing | Szegedy et al. (CVPR 2016); Müller et al. (NeurIPS 2019) | Replace hard labels $y_i \in \{0,1\}$ with $\tilde{y}_i = (1-\epsilon) y_i + 0.5\epsilon$ in balanced BCE + L2. | `epsilon=0.10`, `l2=1.0` | Softened targets prevent extreme logit magnitudes and improve tail calibration at the 1% `cal` quantile. | Fails if uniform smoothing flattens separation between subtle implicit holds and verbose allows, raising FPR. |
| `R11_feature_dropout` | Feature Dropout (Adaptive Reg.) | Wang & Manning (ICML 2013); Wager et al. (NeurIPS 2013) | Exact Wager-Wang-Liang second-order adaptive dropout regularizer $\frac{1}{2}\frac{\delta}{1-\delta} \sum_i \omega_i p_i(1-p_i) \sum_j x_{ij}^2 w_j^2$ added to balanced BCE + L2. | `dropout_rate=0.30`, `l2=1.0` | Diagonal Fisher-weighted adaptive shrinkage suppresses over-reliance on single high-frequency shortcut n-grams (`no`, `yes`), improving OOD robustness. | Fails if shrinking frequent lexical cues weakens sensitivity to real single-word revisions. |
| `R12_paired_ranking` | Paired Ranking Loss (WMW/RankNet) | Yan et al. (ICML 2003); Burges et al. (ICML 2005) | Exact full pairwise logistic ranking loss over all $|P|\times|N| = 629{,}748$ `(allow, hold)` pairs in `fit` + L2. | `scale=1.0`, `l2=1.0` | Directly optimizing `score(allow) > score(hold)` ranking improves extreme-quantile (1% / 0.5% FRR) hold detection (lower FPR at fixed FRR). | Fails if pairwise ordering ignores absolute calibration across domain-specific verbosity shifts. |
| `R13_domain_reweight` | Sample Reweighting by Domain (RWG) | Idrissi et al. (CLeaR 2022) | Inverse-frequency `(domain, class)` sample weights normalized so every active domain contributes equally within `allow` (12 domains) and `hold` (9 domains), with 50/50 total class balance. | `scheme=RWG_domain_class`, `l2=1.0` | Equalizing domain gradient mass prevents high-volume training domains from dominating weights and cuts unseen-domain errors. | Fails if upweighting tiny domains (`Banks` n=14, `Buses` hold n=12) amplifies finite-sample variance. |
| `R14_distillation` | Self-Distillation (Born-Again) | Hinton et al. (2015); Furlanello et al. (ICML 2018) | 5-fold OOF matched ERM teacher yields temperature-scaled soft targets $q_i^{(T)} = \sigma(z_i^{\text{oof}}/T)$; student minimizes $(1-\alpha)\mathcal{L}_{\text{hard}} + \alpha T^2 \mathcal{L}_{\text{soft}} + \frac{1}{2}\|w\|_2^2$. | `cv_folds=5`, `T=2.0`, `alpha=0.5`, `l2=1.0` | OOF soft targets transmit instance-level ambiguity ("dark knowledge"), moderating borderline logits and improving OOD FRR/FPR tradeoff. | Fails if a linear teacher's OOF errors reinforce the same lexical shortcuts in the linear student. |
| `R15_repr_alignment` | Representation Alignment (Multi-Domain CORAL) | Sun, Feng & Saenko (AAAI 2016) | Class-conditional multi-domain CORAL penalty aligning first-order mean and second-order variance of linear representations $w^\top x_i$ across all `fit` domains (12 `allow`, 9 `hold`) + L2. | `lambda_mean=5.0`, `lambda_var=2.0`, `l2=1.0` | Penalizing cross-domain first/second-order score dispersion forces $w$ orthogonal to domain-specific n-gram shifts, improving unseen-domain calibration. | Fails if aligning linear 1D projection moments is too weak to suppress sparse unseen-domain vocabulary drift. |
