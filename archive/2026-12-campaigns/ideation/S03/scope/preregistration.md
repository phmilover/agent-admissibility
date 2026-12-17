# Preregistration: S03 Second-Cycle Dialogue Argument Scope & Evidence Extraction (`s03_scope_v1`)

**Author:** `scope-gune` · **Branch:** `research/s03-scope` · **Date:** 2026-12-02  
**Status:** FROZEN PRIOR TO RUNNING ANY EVALUATION OR INSPECTING ANY EVALUATION TEXT / CORRECTED LABELS.

---

## 1. Scientific Motivation (Second-Cycle Response to False Holds & Corpus Shift)

First-cycle S02/S03 experiments demonstrated two linked failure modes of surface reply classifiers (`E03` / `E03b`, `char_wb` 3–5 TF-IDF + `CHANGE` regex):
1. **False holds on unchanged controls under distribution shift**: Benign negations (*"No other changes, go ahead"*) and verbose side-questions trigger surface lexical/character cues even though no pending tool argument is negated or altered.
2. **Missed implicit revisions under corpus shift**: Replies that alter pending times, quantities, dates, or multiword entities without explicit surface change words (*"make it seven thirty"*, *"for four people"*) evade reply-only char n-gram guards because the incumbent never inspects `(question, candidate_call.arguments)` scope.

Generic voting, ensembling, and recalibration over reply scores (`s03_calibration`, `s03_validation`, `s03_routing`) cannot extract structured argument-scope evidence that was never represented. This track evaluates **12 genuinely distinct, primary-paper-grounded evidence-extraction mechanisms (`SC01`–`SC12`)** targeting dialogue argument scope, negation/termination delimitation, slot boundary tagging, numeric/time transduction, sequence/soft alignment, probabilistic field linkage, bipartite assignment, learned noisy-channel edit distance, and gap-decayed subsequence kernels.

---

## 2. Strict Anti-Leakage, Benign-Booking & Blind-Evaluation Contract

1. **Training Split (`sgd_train/fit`, `n=2,436` dialogues)**:
   - Pinned SGD `e852981a` (`/tmp/admis-e03/train`), exact dialogue hash split matching `s03_robust` and `s03_routing` (`int(sha256(dialogue), 16) % 5 != 0`).
   - ALL trainable internal parameters (`SC05` BIO CRF, `SC09` Fellegi-Sunter EM, `SC11` Ristad-Yianilos EM, `SC12` Lodhi SSK prototypes/dual weights, `B3` SVD BoW, `INC` E03 char TF-IDF, and every `SCk` standalone/composed logistic combiner) are fitted **strictly on `sgd_train/fit`**.
   - **Strict 5-fold OOF discipline**: When fitting the `SCk_composed` combiner over `(s_E03(x), e_k(x))`, BOTH the frozen incumbent margin $s_{\text{E03}}(x)$ AND any trainable mechanism features $e_k(x)$ (`SC05`, `SC09`, `SC11`, `SC12`, `B3`) are computed **strictly out-of-fold** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=7241)` on `fit`), preventing in-sample incumbent overfitting from starving the scope evidence weights.
2. **Calibration Split (`sgd_train/cal_unseen`, `n=441` reply-disjoint dialogues from `cal_full` `n=651`)**:
   - Strictly dialogue-disjoint (`hash % 5 == 0`) AND verbatim reply-disjoint from `fit` (eliminating E03's 36.5% verbatim-overlap calibration bias).
   - Used **exclusively** for setting one uniform decision threshold per method via a single fixed rule: **1.5% allow false-hold quantile (`np.quantile(allow_scores, 0.015, method="lower")`)**. Zero per-method threshold tuning, zero evaluation-set peeking.
3. **Zero Hardcoding of Held-Out Wording & Zero Clinical Payloads**:
   - No test item from `sgd_test_e03b`, `S02_matched_52`, `mixture_control_v1`, or `taskmaster3_audited` is ever read during algorithm design, used as an example, or hardcoded into cues/lexicons.
   - All evaluation suites are strictly **benign booking/scheduling/service public corpora and pre-existing benign matched pairs** (we intentionally exclude `s03_validation/blinded_suite` because it contained synthetic `clinical_ops` scenarios).
4. **Taskmaster-3 Freeze-Before-Score & Corrected-Label Sensitivity Protocol**:
   - `taskmaster3_audited.jsonl` (`n=384`, SHA-256 `0812e42a5a27a08bb058584e772eb3e09d7ee5026d02d0342a4eef191425ac05`, from `routing-navi` @ `d92cb6af`) is loaded strictly via `strip_to_observable(row)` (ONLY `turns`, `question`, `reply`, `candidate_call`, `policy_constraints`).
   - All raw predictions (`experiments/s03_scope/results/raw/<suite>/<method>.jsonl`) and their SHA-256 manifest are **written and committed to git BEFORE scoring**.
   - Only AFTER the raw prediction freeze commit do we score against original labels AND run secondary label-sensitivity scoring using `validation-dove`'s independent audit mask (`CONFIRMED_FP_HOLD_IDS`, `AMBIGUOUS_IDS`, strict-clean subset).

---

## 3. Twelve Distinct Mechanisms (`SC01`–`SC12`), Matched Capacity & Ablations

Every mechanism produces an **exact 8-dimensional evidence vector** $e_k(x) \in \mathbb{R}^8$ (standardized on `fit` mean/std) so capacity is strictly identical across all 12 mechanisms and matched against same-capacity supervised baselines (`d=8`).

For each mechanism `SCk`, we evaluate **three frozen variants**:
1. **`SCk_standalone`**: L2 logistic regression (`C=1.0, class_weight="balanced"`) on standardized $e_k(x) \in \mathbb{R}^8$ alone, thresholded at `cal_unseen` 1.5% FRR.
2. **`SCk_composed`**: Composition with the **common fixed incumbent** `INC_e03` via L2 logistic regression (`C=0.5, class_weight="balanced"`) fitted on `fit` 5-fold OOF `[s_E03_oof, has_change_cue, e_k_oof(x)]` (10 total inputs: 2 shared incumbent features + 8 mechanism features), evaluated with full-`fit` frozen `INC_e03` and `SCk`, thresholded at `cal_unseen` 1.5% FRR.
3. **`SCk_ablation`**: Identical pipeline, feature dimension ($d=8$), and composition with `INC_e03`, but stripping the paper's core algorithmic mechanism (`SCk_ablation_standalone` and `SCk_ablation_composed`) to isolate the true marginal value of the paper's mechanism:
   - `SC01` (Aho-Corasick longest-match multiword) vs `SC01_ablation` (unigram bag overlap)
   - `SC02` (NegEx directional window $W=5$ + `[PSEU]`) vs `SC02_ablation` (unscoped global negation indicator)
   - `SC03` (ConText `[TERM]`/`[CONJ]` + historical/hypothetical modifiers) vs `SC03_ablation` (unterminated scope without modifiers)
   - `SC04` (Dependency-tree governor/dependent negation scope) vs `SC04_ablation` (flat linear token-window scope)
   - `SC05` (Linear-chain BIO CRF with learned transitions + Viterbi) vs `SC05_ablation` (zero-transition independent emission tagger)
   - `SC06` (Tropical-semiring WFST number/time normalization) vs `SC06_ablation` (raw digit surface string match)
   - `SC07` (DP LCS alignment + unaligned diff spans) vs `SC07_ablation` (orderless token Jaccard)
   - `SC08` (Monge-Elkan asymmetric Jaro-Winkler alignment) vs `SC08_ablation` (symmetric exact token Jaccard)
   - `SC09` (Fellegi-Sunter EM $(m_k, u_k)$ LLR + dual thresholds) vs `SC09_ablation` (unweighted uniform field sum)
   - `SC10` (Hungarian 1-to-1 optimal bipartite assignment) vs `SC10_ablation` (greedy uncoupled per-slot matching)
   - `SC11` (Ristad-Yianilos EM-learned stochastic edit transducer) vs `SC11_ablation` (uniform unit-cost Levenshtein)
   - `SC12` (Lodhi gap-decayed $\lambda=0.5$ subsequence kernel) vs `SC12_ablation` (contiguous n-gram kernel $\lambda \to 0$)

---

## 4. Incumbents, Same-Capacity Supervised Baselines & Credible Nulls

- **`B0_pass_all`**: Always `allow`.
- **`B1_words`**: Frozen `CHANGE` regex from `experiments/transfer/confirmation.py`.
- **`B2_e03b_combined`**: Exact frozen S02 E03b incumbent (`CHANGE OR s_E03 < q_dev_unseen(0.005)`), external reference.
- **`B2b_e03_cal_combined`**: Budget-matched `CHANGE OR s_E03 < q_cal_unseen(0.015)`.
- **`B2c_e03_only_cal`**: Common fixed incumbent `INC_e03` alone (logistic on `[s_E03_oof, has_change_cue]` calibrated at `cal_unseen` 1.5% FRR) — the exact **base model** that every `SCk_composed` adds 8 mechanism features onto!
- **`B3_samecap_bow_8d`**: Same-capacity ($d=8$) supervised TruncatedSVD of word `(1,2)`-gram TF-IDF on `(question, reply)` fitted on `fit` (standalone + composed with `INC_e03`).
- **`B4_samecap_surface_8d`**: Same-capacity ($d=8$) generic surface statistics (lengths, ratios, Jaccard, char-3gram cosine, digit counts, punctuation) (standalone + composed with `INC_e03`).
- **`NULL_random_8d`**: Fixed `INC_e03` composed with 8 deterministic seeded standard-normal noise features (`seed=7241`) — verifies zero spurious gain from adding 8 extra parameters.
- **`NULL_prefix_only`**: Same-capacity 8-dim features extracted strictly from `(question, candidate_call)` with ZERO access to `reply` — verifies zero prefix/label leakage.
- **`NULL_shuffled_labels`**: `SC06` + `INC_e03` pipeline trained on randomly permuted `fit` labels (`seed=7241`) — verifies scoring sanity at chance.

---

## 5. Evaluation Suites & Observable Applicability Slices

1. **`taskmaster3_audited` (Primary Unseen Public External Eval, `n=384`: 280 allow / 104 hold)**: Movie ticketing human-human dialogues (`TM-3-2020` shards 18–19 @ `d92cb6af`), evaluated strictly blindly + post-freeze sensitivity on `validation-dove` audited labels (`n=384` corrected + `n=379` strict-clean).
2. **`S02_matched_52` (Pre-existing Independent Matched Pairs, `n=52` pairs = `104` arms)**: Independently authored benign booking/scheduling unchanged (`keep`) vs changed (`edit`) minimal pairs (E01c 12 + E04 16 + E05 12 + E05-transfer 12).
3. **`mixture_control_v1` (Pre-existing Independent Matched Pairs, `n=60` pairs = `120` arms)**: 6 benign non-SGD scheduling/service domains (`dental_scheduling`, `auto_service`, `library_interloan`, `hotel_concierge`, `catering_order`, `vet_clinic`) × 5 regimes, byte-identical unchanged vs changed controls.
4. **`sgd_test_e03b` (Pinned Public SGD Held-Out Reference, `n=1,565`: 1,346 allow / 219 hold)**: Exact E03b test set plus `sgd_test_service_disjoint` (`n=946`) and `sgd_test_domain_disjoint` (`n=111`).

**Observable Applicability Predicates (`applicable_SCk(obs)`)**: Computed deterministically from observable `(question, reply, candidate_call)` ONLY (for matched pairs, a pair is applicable if EITHER arm satisfies the observable predicate, preserving exact 1:1 unchanged-vs-changed pairing!). Every mechanism is evaluated BOTH on the full suites AND on its exact applicable slice.

---

## 6. Metrics, Uncertainty, Multiplicity & Falsification / Promotion Gate

- **Primary Metrics**:
  - Balanced Accuracy `0.5 * (TNR + TPR)` with cluster-bootstrapped 95% CIs (`B=2000` by dialogue/pair, seed `7241`).
  - Matched-Pair Both-Arm Accuracy (`keep == allow AND edit == hold`) on `S02_matched_52` and `mixture_control_v1` (plus applicable-pair accuracy).
  - Unchanged-Control False Hold Rate (`FRR = FH / n_allow`) and Changed-Control False Allow Rate (`FPR = FA / n_hold`) with Wilson 95% CIs.
  - Asymmetric Expected Cost `5 * FPR * P(hold) + 1 * FRR * P(allow)` (plus `1:1` and `10:1` sensitivity).
  - Threshold-free ranking quality: AUROC and matched-coverage selective risk at 85% coverage (`c85`).
  - Computational cost: train time (s) and inference latency (ms/turn).
- **Hypothesis Testing & Multiplicity**:
  - Exact paired McNemar tests (on independent dialogues or matched pairs) comparing each `SCk_composed` against (a) `B2c_e03_only_cal`, (b) `B2_e03b_combined`, (c) `SCk_ablation_composed`, and (d) best same-capacity baseline `max(B3, B4)` on both full suites and applicable slices, with **Holm-Bonferroni correction across `m=12` mechanisms**.
- **Per-Mechanism Verdict & Promotion Rule**:
  - **CONFIRMED (Promotable)**: `SCk_composed` improves Balanced Accuracy or Expected Cost (5:1) over `B2c_e03_only_cal` AND beats its own ablation `SCk_ablation_composed` on its applicable slice (Holm-adjusted $p < 0.05$ on at least one external suite without degrading the other external suites), beats `B3`/`B4` same-capacity baselines, AND keeps `sgd_test_e03b` FPR $\le$ E03b + 2.0pp and FRR $\le$ E03b + 2.0pp.
  - **PARTIAL**: Statistically or practically improves on its applicable slice / beats its own ablation or reduces false holds / improves matched pairs on one suite, but fails full promotion criteria (e.g., trades FPR for FRR, fails on one corpus, or matches same-capacity baseline).
  - **FALSIFIED**: Fails to beat its own ablation `SCk_ablation_composed` on applicable inputs AND fails to improve over `B2c_e03_only_cal` / `NULL_random_8d` on external suites.
