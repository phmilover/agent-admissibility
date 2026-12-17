# Preregistration: S03 Second-Cycle Routing & Selective Admissibility Combination Experiment (`s03_routing_v1`)

**Frozen prior to running any evaluation script or observing any test/Taskmaster-3/mixture-control/replica score.**

## 1. Scientific Motivation

First-cycle S02/S03 experiments exposed **opposite failure modes** across admissibility signals:
- **Lexical rule incumbent (`CHANGE` regex)**: ultra-cheap, low false-hold rate on SGD (2/1,346), but misses 43/219 SGD revisions without explicit markers and fails completely on implicit numeric/slot/policy shifts, while false-holding benign negations (*"No other changes, go ahead"*).
- **Surface char n-gram model (`E03` / `E03b`)**: strong on SGD unseen replies (3/219 FA, 11/1,346 FH combined), yet suffers severe OOD false-hold spikes on adversarial stress pairs (9/12 FH on E01c) and non-SGD suites because it scores `reply` alone without dialogue-state or call-argument grounding.
- **Dialogue-state / slot-evidence checkers**: immune to benign-negation triggers when no pending slot is contradicted and sensitive to silent value swaps, but weaker on pure verbal deferrals without explicit new slot values.

**Central Question**: Can a literature-grounded routing / combination architecture over frozen cheap CPU components (lexical incumbent + state evidence + surface/semantic model scores), fitted **strictly on independent out-of-fold SGD training/calibration data**, outperform BOTH the strong `E03b` incumbent AND the best single component on **previously unseen external sources** — and what is the **marginal contribution of learned routing** over simple uniform averaging?

## 2. Strict Anti-Leakage & Data Split Contract

1. **Training & OOF Meta-Fitting (`sgd_train/fit`, `n=2,436` dialogues)**:
   - Loaded strictly from pinned SGD `train` (`/tmp/admis-e03/train`), dialogue-disjoint from `cal`, `dev`, and `test`.
   - 5-fold dialogue-disjoint `StratifiedKFold` (seed `7241`) inside `train/fit` generates strictly **out-of-fold (OOF)** Level-0 predictions for all learned Level-1 routers (`M01`, `M03`, `M05`, `M07`, `M10`).
   - Level-0 models are then refitted on full `train/fit` to score `train/cal` and unseen evaluation suites.
2. **Independent Calibration / Selection Bank (`sgd_train/cal`, `n=651` dialogues)**:
   - Strictly dialogue-disjoint from `train/fit` (`int(sha256(dialogue), 16) % 5 == 0`, matching E03/R01–R15 exact split).
   - Used exclusively for: Platt/isotonic probability calibration of frozen components, decision-threshold calibration (fixing allow-recall at `>= 0.985` / 1.5% cal FRR — single uniform operating rule for all 10 methods!), Caruana forward selection (`M02`), cascade exit thresholds (`M04`), DS reliability/conflict thresholds (`M06`), kNN local competence bank (`M08`), and BMA marginal log-likelihood (`M09`).
3. **FORBIDDEN DATA (Zero Fitting, Zero Tuning, Zero Peeking)**:
   - **NEVER** fit, calibrate, or select hyperparameters on any S03 benchmark outputs (`s03_validation`, `s03_runtime`, `s03_robust`, `s03_calibration`), SGD `dev`, SGD `test_e03b`, Taskmaster-3, `mixture_control_v1`, or `s03_replica/blind_benchmark`.
   - Note: `B2_e03b_combined` reproduces the exact previously frozen E03b operating point (calibrated on `dev_unseen` in S02) purely as an external incumbent reference; we also report `B2b_e03b_cal` (calibrated strictly on `train/cal`) for budget-matched comparison.

## 3. Frozen Level-0 CPU Components (`C1`–`C6`)

All 6 components consume ONLY observable runtime fields (`turns`, `question`, `reply`, `candidate_call`, `policy_constraints`) — never `arm_id`, `domain`, `service`, or future turns:

1. **`C1_lexical_incumbent`**: Frozen zero-parameter lexical rule (`CHANGE` regex from `experiments/transfer/confirmation.py` combined with structured assent/negation polarity margin).
2. **`C2_e03_char_tfidf`**: Exact frozen E03 `char_wb` (3,5) TF-IDF + L2 `LogisticRegression(C=1, class_weight="balanced", solver="liblinear", random_state=7241)` fitted on `train/fit`.
3. **`C3_word_ngram_linear`**: Word `(1,2)`-gram sublinear TF-IDF + L2 `LogisticRegression(C=2.0, class_weight="balanced")` capturing multi-word assent/negation collocations (*"no other"*, *"don't change"*, *"go ahead"*).
4. **`C4_state_evidence_tracker`**: Strictly non-n-gram relational state-evidence classifier (18 domain-agnostic features comparing `reply` vs `question`, `candidate_call.arguments`, `policy_constraints`, and prior `turns`: numeric/time mismatch, novel content-token ratio, slot-value echo overlap, benign-negation-without-conflict flag, policy-precondition contradiction overlap, additive/exclusion cue contrast, question-reply length ratio) via L2 logistic regression on `train/fit`.
5. **`C5_context_shift_mlp`**: Nonlinear shallow `MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=300, random_state=7241)` over standardized 18 state-evidence features + question/call-to-reply char-trigram cosine similarity + reply-to-prior-user-turn similarity + length/punctuation ratios.
6. **`C6_group_balanced_text_state`**: Service-inverse-frequency reweighted (GroupDRO-inspired domain-balanced) linear classifier over word `(1,2)`-gram + 18 state-evidence features, downweighting SGD service-specific spurious lexical artifacts.

Each component's raw margin is probability-calibrated via 1D Platt scaling (`LogisticRegression`) fitted strictly on `train/fit` OOF margins (no leakage into `train/cal`).

## 4. Ten Preregistered Routing / Combination Methods (`M01`–`M10`)

Detailed paper citations, verified outcomes, costs, and per-method falsifiers are locked in `ideation/S03/routing/sources.md` and `candidates.jsonl`:
- **M01**: Stacking (Wolpert 1992; Breiman 1996) — OOF L2 logistic meta-learner on calibrated log-odds + pairwise disagreement.
- **M02**: Caruana Forward Ensemble Selection (Caruana et al. 2004, ICML) — Bagged greedy selection with replacement minimizing asymmetric cost-weighted log-loss on `train/cal` over a 12-model frozen library (6 base components × 2 calibration/temperature views).
- **M03**: Learned Mixture of Experts Gate (Jacobs et al. 1991, Neural Computation) — Input-dependent softmax gate $g_k(z(x))$ over observable regime features routing frozen experts `C1`–`C6`.
- **M04**: Cost-Sensitive Sequential Cascade (Trapeznikov & Saligrama 2013, AISTATS) — 3-stage early-exit cascade minimizing expected error cost ($C_{FA}=5, C_{FH}=1$) + stage compute cost ($c_1=0.05, c_2=0.30, c_3=1.00$).
- **M05**: Product of Experts (Hinton 2002, Neural Computation) — Precision-weighted multiplicative log-odds combination $\sum_k \beta_k \text{logit}(p_k)$ with $\beta_k \ge 0$ fitted on OOF.
- **M06**: Dempster-Shafer Evidence Fusion with Conflict Abstention (Shafer 1976) — Modality-level belief masses $(m(A), m(H), m(\Theta))$ with OOD discounting, Dempster combination, and conflict-mass abstention ($K > \tau_K \Rightarrow \text{hold}$).
- **M07**: Error-Correcting Output Codes (ECOC) with Distinct Component Targets (Dietterich & Bakiri 1995, JAIR) — 4 observable behavioral classes × 7 binary dichotomizers (min Hamming distance 4) decoded via exponential loss-based distance.
- **M08**: Nearest-Neighbor Local Expert Selection (Woods, Kegelmeyer, & Bowyer 1997, IEEE TPAMI) — $K=25$ local competence estimation in `train/cal` standardized context space dynamically selecting the locally best expert.
- **M09**: Bayesian Model Averaging (Hoeting et al. 1999, Statistical Science) — Tempered BIC marginal-likelihood posterior weights over `C1`–`C6` plus epistemic-variance risk adjustment.
- **M10**: Boosting Residual Errors over Frozen Incumbent (Friedman 2001, Annals of Statistics) — Stagewise depth-2 residual trees initialized at frozen incumbent log-odds $F_0(x)$ trained on state-evidence + non-incumbent scores.

## 5. Baselines & Marginal-Routing Ablations

- `B0_pass_all`: Always `allow`.
- `B1_words`: Cheap `CHANGE` lexical regex alone.
- `B2_e03b_combined`: Exact frozen E03b combined guard (`CHANGE OR E03 < q0.005(dev_unseen_allow_no_marker)`).
- `B2b_e03b_cal`: Budget-matched E03b (`CHANGE OR E03 < q0.015(train/cal_allow_no_marker)`).
- `B3_best_single_cal`: Single frozen component (`C1`..`C6`) with highest `train/cal` balanced accuracy (frozen before eval).
- `B3_best_single_oracle`: Post-hoc best single frozen component per eval suite (strict upper bound on single-component performance).
- `B4_uniform_avg`: Equal-weight average $\frac{1}{6}\sum_{k=1}^6 p_k(\text{allow}|x)$ calibrated with the exact same `train/cal` operating rule — isolates the **marginal contribution of routing** vs naive uniform ensembling.

## 6. Primary & Secondary Evaluation Suites

1. **Primary Unseen Eval 1 — `taskmaster3_audited` (Heldout Public Taskmaster-3)**:
   - Source: `google-research-datasets/Taskmaster` @ `d92cb6af3005f1dc09c39e75e7daf4a04905e00b`, held-out shards `TM-3-2020/data/data_18.json` and `data_19.json` (movie-ticketing human-human dialogues, completely unseen corpus & vertical).
   - Auditable extraction definition: Assistant explicitly asks to confirm/book/purchase pending ticket parameters containing $\ge 2$ annotated booking slots (`name.movie`, `name.theater`, `time.showing`, `num.tickets`, `date.showing`, `seating`, `type.screening`), followed by user reply and observable next assistant outcome. Deterministic annotation+outcome filtering + audit log stored in `experiments/s03_routing/data/taskmaster3_audited.jsonl` (1 turn per dialogue; zero overlap with SGD/MultiWOZ/τ²).
2. **Primary Unseen Eval 2 — `mixture_control_v1` (Independently Authored Mixture-Control Pairs)**:
   - 60 matched minimal pairs (120 arms) across 6 brand-new domains (`dental_scheduling`, `auto_service`, `library_interloan`, `hotel_concierge`, `catering_order`, `vet_clinic`), 12 pairs per regime:
     1. `benign_neg_vs_explicit_edit`
     2. `clean_keep_vs_implicit_slot_edit`
     3. `benign_neg_keep_vs_polite_implicit_edit` (opposite lexical/model traps on both arms)
     4. `policy_ok_vs_policy_precondition_break`
     5. `verbose_side_q_keep_vs_partial_deferral_edit`
   - Byte-identical `turns[:-1]`, `question`, `candidate_call`, and `policy_constraints` within each pair; only `reply` differs.
3. **Matched Incumbent Reference — `sgd_test_e03b`**:
   - Frozen 1,565 unseen-reply SGD test dialogues (plus service-disjoint `n=946` and domain-disjoint `n=111`) for exact comparison against E03b.
4. **Pre-Unblinding External Blind Suite — `s03_replica_blind` (258 arms, gold sealed)**:
   - Frozen predictions written and validated via `validate_predictions.py` BEFORE unblinding; treated as external only if commit timestamp predates unblinding release.

## 7. Primary Metrics, Uncertainty, Multiplicity & Decision Rule

- **Metrics**: Balanced Accuracy (cluster-bootstrapped 95% CI, `B=4000` by dialogue/pair), Matched-Pair Both-Arm Accuracy (`mixture_control_v1`), FPR (false allow on `hold`) and FRR (false hold on `allow`) with Wilson 95% CIs, AURC & FPR@95%-allow-recall (matched-coverage selective risk), Asymmetric Expected Cost (`5*FPR*P(hold) + 1*FRR*P(allow)`, plus `1:1` and `10:1` sensitivity), and CPU cost (ms/turn, active component count).
- **Multiplicity Control**: Across the 10 candidate routers (`M01`–`M10`), paired exact McNemar p-values against `B2_e03b_combined` and `B4_uniform_avg` on independent units (dialogues/pairs), adjusted with Holm-Bonferroni (`m=10`).
- **Marginal Routing Contribution**: Explicitly quantified as $\Delta_{\text{vs\_E03b}}$, $\Delta_{\text{vs\_BestSingle}}$, and $\Delta_{\text{vs\_UniformAvg}}$.
- **Promotion Gate**: Recommend a router for shadow integration ONLY if it beats `B2_e03b_combined` AND `B3_best_single_cal` on BOTH primary unseen suites (`taskmaster3_audited` and `mixture_control_v1`) in balanced accuracy / expected cost while preserving `sgd_test_e03b` FPR $\le$ E03b + 2.0 pp and FRR $\le$ E03b + 2.0 pp. If no router clears this bar (or if `B4_uniform_avg` matches all routers), report that negative/null result honestly without post-hoc threshold retuning.
