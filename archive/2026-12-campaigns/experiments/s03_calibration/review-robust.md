# Independent Audit of `research/s03-robust-training`

- **Auditor**: `quick-demo` (independent reviewer, read-only on `research/s03-robust-training`)
- **Audited target**: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-robust-training-20261202`
  - Preregistration commit: `cd694720ee97ff51e618fab4e08ba939835137db`
  - Implementation & results commit: `3c225f33315d360624a2fd7ee49c303c274cbb37`
  - HEAD checked: `483f645`
- **Scope**: Original paper fidelity (all 15 methods), equal fit data/features/regularization parity, gold isolation, replica overlap mask, raw prediction SHA-256 integrity, and independent baseline + ablation re-runs.

---

## 1. Executive Summary & Pass/Fail Checklist

| Audit Axis | Verdict | Evidence |
|---|---|---|
| **Gold isolation & blinding** | **PASS** | Zero references to `reference_key.jsonl`, `checklist_key.jsonl`, `sealed_gold.jsonl`, or `sealed_tau2_exec.json` anywhere in `experiments/s03_robust/`. `load_blinded_inputs()` enforces forbidden-key checks and `MANIFEST.json` SHA-256 verification. `run_all.py` writes all 80 blinded prediction files before invoking `score_blinded.py`. |
| **Raw predictions integrity** | **PASS** | All 80 blinded JSONLs and 40 replica JSONLs match `summary.json` SHA-256 hashes (0 mismatches). |
| **Baseline & method re-run** | **PASS** | `test_integrity.py` passes 3/3 tests (`0.995s`). Independent re-run of `control_erm_liblinear`, `control_erm_lbfgs`, `R02_group_dro`, `R13_domain_reweight`, and `baseline_words` matched `predictions_sgd_test.jsonl.gz` with `dec_exact=True, max_score_diff=0.00e+00`, and reproduced exact replica SHA-256s (`baseline_words`: `4427d23bd472...`; `control_erm_lbfgs__standalone_cal1pct`: `89156323b7c5...`). |
| **Equal fit data & features** | **PASS w/ CAVEATS** | All 15 methods use strictly `fit` (`N=2,436`), frozen `char_wb` 3–5 TF-IDF (`vocab=7,560`), and `cal` (`N=651`) calibration. However, 4 methods break matched regularization or 50/50 class-weight parity (`R02` `l2=3.0` + `55.9/44.1%`, `R09` `58.0/42.0%`, `R06` implicit `2.0x` L2, `R08` `53.2/46.8%` + heuristic synthetic text). |
| **Original paper fidelity** | **MIXED (7 faithful, 8 caveats/analogues)** | Exact/faithful math on `R01`, `R04`, `R10`, `R11`, `R12`, `R13`, `R14`; substantive confounds or simplified analogues on `R02`, `R03`, `R05`, `R06`, `R07`, `R08`, `R09`, `R15` (detailed in §2–§3). |
| **Overlap mask & finalist basis** | **NEEDS CLARIFICATION** | Exact `(q, r)` overlap (`0/258`) and exact `reply`-only overlap (`0/258` on `fit`/`cal`/`dev`, `5/258` on `test_e03b`) verified. However, two submitted "dev-selected" finalists (`R03__hybrid`, `R08__hybrid`) were worse than ERM on dev and only stood out on `test_e03b`/`s03_blinded_suite`; punctuation-stripped (`2` in `fit`, `7` in `test_e03b`) and E01 (`5` exact) overlaps were omitted. |

Overall, `research/s03-robust-training` is **exceptionally clean on blinding, reproducibility, statistical rigor (BH-FDR `m=15`), and honest negative reporting (`0/15` promoted over ERM/E03b on frozen SGD test)**. The actionable issues below concern **mechanism attribution, subtle weighting/regularization confounds, paper-fidelity labeling, and finalist selection transparency**.

---

## 2. Actionable Issues (Ranked by Severity)

### [HIGH] Issue 1 — Finalist selection misattribution vs `replica_overlap_mask.json` (`report.md` L118–135)
- **Observation**: `report.md` L118 describes the submitted replica finalists as *"Dev-selected finalists (strictly by `sgd_dev_unseen` + `sgd_dev_service_disjoint`, zero test/replica exposure)"*, and submits `R03_cvar_dro__hybrid_cal05pct` and `R08_counterfactual_aug__hybrid_cal05pct` alongside `R02` and `R13`.
- **Evidence**: On `sgd_dev_unseen` (`report.md` Table 3, L57–66):
  - `control_erm_lbfgs__hybrid_cal05pct`: `2/184` FPR, `20/1064` FRR.
  - `R03_cvar_dro__hybrid_cal05pct`: **`4/184` FPR** (worse than ERM), `18/1064` FRR — it only stood out on `sgd_test_e03b` (`2/219, 13/1346`).
  - `R08_counterfactual_aug__hybrid_cal05pct`: `2/184` FPR, **`24/1064` FRR** (worse than ERM) — it only stood out on `s03_blinded_suite` (`13/60`).
- **Actionable fix**: Separate strictly dev-selected finalists (`R02_group_dro__standalone`, `R13_domain_reweight__standalone`, `R02_group_dro__hybrid`) from test/blinded-screened diagnostics (`R03__hybrid`, `R08__hybrid`), and require the 5-arm `dev_or_screening_selected_methods_reply_overlap` exclusion mask (`rep_0089, rep_0135, rep_0185, rep_0188, rep_0208`) for any finalist informed by `sgd_test_e03b` or `s03_blinded_suite`.

### [MEDIUM] Issue 2 — `R02_group_dro` confounds Group DRO with `l2=3.0` and `55.9/44.1%` class-weight drift (`methods.py` L399–468)
- **Observation**: Unlike `control_erm_lbfgs` (`l2=1.0`, exact 50/50 class balance, L-BFGS), `R02_group_dro` uses `l2=3.0`, 250-step Adam (`||gw||=1.64e-4, |gb|=7.15e-4`), and domain-only groups (merging classes, with 3 single-class `allow`-only domains `Banks`, `Calendar`, `RentalCars` and no Sagawa et al. $C/\sqrt{n_g}$ size adjustment). Because 3/12 domains contain only `allow`, the final simplex weights `q` yield an effective class share of **`55.86% allow / 44.14% hold`** (vs `50/50`).
- **Independent ablation re-run (`ERM l2=3.0` vs `ERM l2=1.0` vs `R02_group_dro l2=3.0`)**:
  - `standalone_cal1pct` (`FPR / FRR`):
    - `ERM_l2=1.0` (`||w||=18.48`): `dev_u 1/49`, `dev_sd 0/41`, `test 0/41`, `test_sd 0/27`
    - `ERM_l2=3.0` (`||w||=12.77`): `dev_u 1/43`, `dev_sd 0/35`, `test 0/40`, `test_sd 0/26`
    - `R02_group_dro (l2=3.0)` (`||w||=12.71`): `dev_u 1/35`, `dev_sd 0/28`, `test 0/37`, `test_sd 0/26`
  - `hybrid_cal05pct` (`FPR / FRR`):
    - `ERM_l2=1.0`: `dev_u 2/20`, `test 3/18`, `test_sd 3/11`, `test_dd 1/1`
    - `ERM_l2=3.0`: `dev_u 2/27`, `test 3/22`, `test_sd 3/15`, `test_dd 1/1`
    - `R02_group_dro (l2=3.0)`: `dev_u 3/17`, `test 2/19`, `test_sd 2/12`, `test_dd 0/0`
- **Takeaway & fix**: Plain `ERM l2=3.0` explains ~43% of `R02`'s `dev_unseen` standalone FRR drop and 100% of its `test_service_disjoint` drop (`27 -> 26`), though `R02` does differ genuinely on `hybrid_cal05pct` (where `ERM l2=3.0` worsens FRR). Add `control_erm_l2=3.0` (or test `R02` at `l2=1.0` and with `(domain, class)` groups) before attributing `R02`'s gain to minimax Group DRO rather than regularization + class-prior shift.

### [MEDIUM] Issue 3 — `R09_mixup` sample-weight formula breaks 50/50 class balance (`methods.py` L676–677)
- **Observation**: `y_mix = lam * y[idx1] + (1 - lam) * y[idx2]` is paired with `sw_mix = (lam * sw[idx1] + (1 - lam) * sw[idx2]) / n_mult`. Whenever an `allow` (`sw=0.569`) mixes with a `hold` (`sw=4.143`), the large `hold` sample weight multiplies the `allow` portion of `y_mix` equally, inflating `allow` total target mass.
- **Verified effect**: Effective target weight in `R09_mixup` is **`1419.8 allow (58.0%)` vs `1027.8 hold (42.0%)`** (instead of `50.0% / 50.0%`). This unintended prior shift toward `allow` confounds `R09`'s dev-significant FRR drop (`49 -> 40` dev, `41 -> 34` test, `+1` FPR).
- **Actionable fix**: For exact convex mixing of weighted BCE losses, use `y_mix = (lam * sw[idx1] * y[idx1] + (1 - lam) * sw[idx2] * y[idx2]) / (lam * sw[idx1] + (1 - lam) * sw[idx2])` (or log the 58/42 class-weight shift as a confound).

### [MEDIUM] Issue 4 — `R03_cvar_dro` embeds 7.29x class weights inside the CVaR tail (`methods.py` L174–177)
- **Observation**: `ell = sw * (softplus(z) - y * z)` puts class-balanced weights (`sw_hold=4.143` vs `sw_allow=0.569`, a **7.29x ratio**) *inside* the per-example loss prior to taking the top-25% CVaR tail (`ell >= eta`).
- **Verified effect**: At the optimum `eta* = 0.1099`, **48.3% of `hold` rows (`142/294`)** vs only **6.5% of `allow` rows (`140/2142`)** exceed `eta*` (`282/2436 = 11.6%` overall above `eta*`). Rather than class-neutral tail-risk DRO over unweighted losses (Levy et al., NeurIPS 2020), `R03` predominantly upweights `hold` examples. Document this explicitly (or evaluate class-stratified / unweighted CVaR).

### [MEDIUM] Issue 5 — `R05_confident_learning` 0-pruning reflects high balanced-OOF thresholds, not zero label errors (`methods.py` L512–520)
- **Observation**: `R05` computes OOF probabilities from *class-balanced* LR (not empirical-prior calibrated posteriors as in Northcutt et al., JAIR 2021) and prunes only items crossing `probs[:, j] >= t_j` (`t_hold = 0.8993`, `t_allow = 0.9238`), omitting Northcutt et al.'s `prune_by_noise_rate` / `prune_by_class` ranking.
- **Verified effect**: 5-fold OOF actually makes **15 classification errors at 0.5** (`12` allow, `3` hold), with `max P(hold | y=allow) = 0.8745` just below `t_hold = 0.8993` (`max P(allow | y=hold) = 0.6521`). Thus `pruned_total = 0` (making `R05` bit-identical to `control_erm_lbfgs`) shows zero *extreme-confidence (>0.90)* contradictions under balanced weights, not zero SGD label noise.

### [MEDIUM] Issue 6 — Replica overlap audit omissions (`audit_replica_overlap.py` L104–121)
- **Verified true**: Exact `(question, reply)` overlap = `0/258`; exact normalized `reply`-only overlap = `0/258` on `fit`/`cal`/`dev`/`e01c`/`s03_blinded`/`s02_e04_e05`, and `5/258` on `sgd_test_e03b` (`rep_0089, rep_0135, rep_0185, rep_0188, rep_0208` — e.g. `'That is confirmed to proceed now.'`, `'Correct, thank you so much.'`).
- **Omissions verified independently**:
  1. **Punctuation-stripped reply normalization** (relevant for `char_wb` 3–5 n-grams): yields **2 arms** in `fit` (`rep_0136: 'Yes, that works!'`, `rep_0245: 'Yes please do that'`), **1** in `cal` (`rep_0136`), **3** in `dev_all` (`rep_0136, rep_0146, rep_0245`), and **7** in `test_e03b` (+`rep_0030`, `rep_0175`).
  2. **E01 excluded dialogues (844 dialogues)** were omitted from `sources_rep`: exact normalized reply overlap is **5 arms** (`rep_0023, rep_0140, rep_0221, rep_0223, rep_0245`; 6 punctuation-stripped). Does not leak into `R01–R15` training (which excludes E01), but should be recorded when evaluating `CHANGE` regex heuristics derived during E01c.

### [LOW] Issue 7 — Secondary regularization & simplified-analogue bookkeeping (`R06`, `R07`, `R08`, `R15`)
- **`R06_dataset_cartography`** (`methods.py` L558): trains on 50% of `fit` (`N=1,218`) with unnormalized `l2=1.0`, doubling effective L2 regularization (`2.0x`) relative to `control_erm_lbfgs` (unlike `R01` L385 and `R08` L644 which explicitly renormalized weights to `N_fit = 2,436`).
- **`R07_irm`** (`methods.py` L231–240): includes 3 single-class (`allow`-only) environments where `p - y < 0` everywhere, so forcing `g_e = 0` pushes logits/weights upward (`||w|| = 25.09`, largest of all 15 models), directly driving its `+15` test FPR regression.
- **`R08_counterfactual_aug`** (`methods.py` L599–655): simplified heuristic string-edit analogue (3 fixed prefixes `"No changes needed, "`, `"Actually, "`, `"No problem, "` + regex cue stripping) rather than human semantic counterfactuals (Kaushik et al. 2020); applying `0.5x` synthetic weighting *after* `balanced_weights(y_aug)` shifts effective class balance to `53.24% allow / 46.76% hold`.
- **`R15_repr_alignment`** (`methods.py` L323–367): supervised multi-domain **1D scalar-projection moment-alignment analogue** (`w^T x` mean/variance), not Sun et al. (2016)'s unsupervised $d \times d$ source-target covariance CORAL.

---

## 3. Per-Method Fidelity & Parity Summary Table

| ID | Fidelity Classification | Equal Data/Features/L2/Balance? | Audit Note |
|---|---|---|---|
| `R01_jtt` | Faithful linear analogue (no val group tuning by design) | Yes (`N=2436` normalized, `l2=1.0`) | Exact Stage-1 SGD errors (`44`: 42 allow, 2 hold) upweighted 6x. |
| `R02_group_dro` | Simplified domain-only analogue (no `(dom, cls)` or $C/\sqrt{n_g}$) | **No** (`l2=3.0`, Adam, `55.9/44.1%` class share) | Plain `ERM l2=3.0` explains ~43% of dev FRR drop and 100% of `test_sd` drop; add `l2=3.0` control. |
| `R03_cvar_dro` | Exact smooth R-U CVaR on *class-weighted* losses | Caveat (`sw` inside tail -> 48.3% hold vs 6.5% allow in tail) | Best pure-train/cal hybrid on test (`2/219, 13/1346`), but was not best on dev (`4/184` FPR). |
| `R04_focal_loss` | **Faithful** (exact Lin et al. 2017) | Yes | Exact gradient verified; null effect on test. |
| `R05_confident_learning` | Simplified threshold-only (balanced OOF, no PBNR/PBC) | Yes (0 pruned -> identical to ERM) | 15 OOF errors@0.5 missed because `max P(hold|allow)=0.8745 < t_hold=0.8993`. |
| `R06_dataset_cartography` | Faithful dynamics selection | **No** (50% N -> implicit `2.0x` L2) | Normalize weights to `N_fit` to isolate selection from `2x` L2. |
| `R07_irm` | Faithful IRMv1 (scales `w` & `b`) | Caveat (3 single-class envs force `||w||=25.09`) | Cleanly explains adverse FPR `+15` tradeoff. |
| `R08_counterfactual_aug` | Simplified 3-prefix string-edit analogue | Caveat (`53.2/46.8%` balance; +748 synthetic rows in frozen vocab) | Flag as heuristic augmentation analogue; not dev-selected for replica. |
| `R09_mixup` | Sparse TF-IDF MixUp with **skewed sample-weight mix** | **No** (`58.0/42.0%` allow/hold weight skew) | Unintended allow-prior shift confounds dev/test FRR drop. |
| `R10_label_smoothing` | **Faithful** (exact Szegedy 2016 / Müller 2019) | Yes | Cleanest regularization-side calibration diagnostic alongside `R13`. |
| `R11_feature_dropout` | **Faithful** (exact Wager-Wang-Liang 2013 Eq. 8) | Yes | Exact second-order Fisher-diagonal penalty verified. |
| `R12_paired_ranking` | **Faithful** (exact full-pair WMW/RankNet, 629,748 pairs) | Yes | Exact gradient verified; null effect vs ERM. |
| `R13_domain_reweight` | **Faithful** (exact Idrissi et al. 2022 RWG) | Yes (`weight_sum=2436.0`, exact 50/50) | Cleanest strictly matched candidate in the track (dev `q=0.0084`, test `-6` FRR, `0` FPR, `p=0.070`). |
| `R14_distillation` | **Faithful** (exact binary OOF Hinton/Furlanello KD) | Yes (5-fold OOF teacher) | Exact $T^2$-scaled soft loss verified; null effect as expected for 1D linear logits. |
| `R15_repr_alignment` | Simplified 1D projection-moment analogue (not $d\times d$ CORAL) | Yes | Label clearly as 1D projection-moment alignment, not unsupervised CORAL. |
