# Outcomes & Promotion Verdict — S03 Second-Cycle Scope & Argument Evidence Track (`s03_scope_v1`)

**Author:** `scope-gune` · **Branch:** `research/s03-scope` · **Date:** 2026-12-02  
**Preregistration freeze:** `dbba831` · **Blind raw-prediction freeze (before scoring):** `293e0be`

---

## 1. Executive Summary & Promotion Verdict

- **Promotion Verdict: `0/12 CONFIRMED` (DO NOT PROMOTE ANY SINGLE MECHANISM AS A STANDALONE OR LINEARLY COMPOSED REPLACEMENT FOR `E03b`).**
- **Preregistered Verdict Tally (`SC01`–`SC12`, uniform zero-special-casing rule):** `0` **CONFIRMED** · `9` **PARTIAL** (`SC03`, `SC04`, `SC05`, `SC06`, `SC07`, `SC09`, `SC10`, `SC11`, `SC12`) · `3` **FALSIFIED** (`SC01`, `SC02`, `SC08`).
- **Compute Cost:** `31.85s` total CPU to fit all 12 mechanisms (including 5-fold OOF internal EM/CRF/SSK training on `sgd_train/fit`), 12 ablations, and 12 baselines/nulls, and generate all 240 frozen raw prediction files (`0` GPU forwards, `0.021–0.959 ms/turn` inference).
- **Anti-Leakage & Controls Verified:**
  - Exact E03 reproduction: `max_abs_diff = 0.00e+00` vs frozen `experiments/results/E03-dev/reply-veto.json.gz`.
  - 14/14 algorithmic, CRF finite-difference gradient (`<1e-5`), analytical Lodhi SSK (`12` decimal places), and `strip_to_observable` integrity unit tests passed.
  - Credible nulls at chance: `NULL_prefix_only` = `50.0%` TM3 / `0/52` S02 / `0/60` MC_v1; `NULL_shuffled_labels` = `50.3%` TM3 Corr384 / `0/52` S02; `NULL_random_8d_composed` = `95.5%` TM3 (< `B2c` `96.4%`).
  - Zero clinical payloads anywhere (`s03_validation/blinded_suite` excluded).

---

## 2. Key Empirical Findings Across Corpora & Ablations

1. **Taskmaster-3 External Public Corpus (`n=384`) & `validation-dove` Label Sensitivity (`Corr384` / `Strict-Clean 379`)**:
   - Relabeling the 4 confirmed FP-holds raises `B2_e03b_combined` from `94.5%` (`8/9`) to `96.4%` (`4/9`) and `B2c_e03_only_cal` from `96.4%` (`3/12`) to `97.0%` (`1/14`, Strict-Clean `97.3%` `1/12`).
   - **`SC09` (Fellegi-Sunter EM field linkage)** cuts Taskmaster-3 false holds **in half** (`3/6`, `2.1%` FRR vs `4.3%` B2c / `3.2%` E03b; `97.5%` Orig / `97.4%` Corr384 / `97.9%` Strict-Clean; lowest Cost 1:1 `0.0234`), cuts SGD Test false holds (`1/17`, `99.1%`, `1.3%` FRR; `0/1` `99.4%` domain-disjoint), and delivers the **only raw-significant composed ablation win on TM3** (`+10/-1, p=0.012` vs unweighted field-sum ablation; standalone `86.7%`/AUC `0.989` vs `75.5%`/`0.943`). However, Holm-Bonferroni `q=0.144` across `m=12` and unweighted sum beat SGD-fitted EM on synthetic `MC_v1` standalone (`35/60` vs `22/60`).
   - **`SC07` (DP LCS phrase alignment)** achieves the highest Taskmaster-3 accuracy and lowest 5:1/10:1 cost (`97.7%` Orig `1/10`, Cost5:1 `0.0391`; `97.7%` Corr384 `0/13`; **`98.2%` Strict-Clean `0/10` — zero false allows**), narrowly beating orderless Jaccard (`+2/-1`), but degrades on S02 (`1/52`) and MC_v1 (`13/60`).
   - **`SC11` (Ristad-Yianilos EM learned edit)** reaches `97.6%` TM3 Orig (`1/11`, Cost5:1 `0.0417`; `97.5%` Strict-Clean) and `6/52` S02 (beating unit-Levenshtein `5` vs `2` on S02 applicable pairs), but drops to `12/60` on MC_v1.

2. **Pre-Existing Independent Matched Pairs (`S02_matched_52` & `mixture_control_v1`) & Unchanged-Control False Holds**:
   - **`SC03` (ConText termination/cancellation scope, W13-5635)** delivers the strongest cross-corpus OOD matched-pair transfer: **`25/60` (`67.5%`, FRR cut `56.7% -> 50.0%`) on `MC_v1`** and **`6/52` (`52.9%`, FRR cut `84.6% -> 75.0%`) on `S02`**, outperforming `B2_e03b_combined` (`18/60`, `4/52`), `B2c_e03_only_cal` (`20/60`, `2/52`), same-capacity `B3`/`B4` (`17–20/60`, `2–3/52`), `NULL_random_8d` (`21/60`, `2/52`), its own unterminated ablation (`21/60`, `3/52`), AND directly outperforming **`SC02` (NegEx)** (`25/60` vs `21/60`, `6/52` vs `2/52`, `13.3%` MC_v1 disagreement). It is the only mechanism to solve pairs in both benign-negation regimes (`1/12` + `1/12`). However, SGD Test FRR rises to `3.05%` (`0/41`), failing the E03b +2.0pp guardrail.
   - **`SC10` (Hungarian optimal bipartite assignment)** achieves the lowest S02 unchanged-control FRR (`61.5%` vs `84.6%` B2c), tied-best S02 pairs (`7/52`, beating greedy ablation `5` vs `2` on applicable pairs), `10/12` MC_v1 implicit slot edits, `97.5%` TM3 Strict-Clean, and `99.0%` SGD Test (`1/21`).

3. **Clean Standalone Ablation Proofs vs Linear-Composition Bottleneck**:
   - **`SC06` (Tropical-semiring WFST)** beats raw-digit matching across all 4 suites standalone (`+13.1pp` TM3 `79.3%` vs `66.2%`, `+8.6pp` SGD `71.9%` vs `63.3%`, `19/60` vs `15/60` MC_v1, `3/52` vs `1/52` S02), yet composed `SC06` over-holds under OOD numeric-heavy shift (`4/45` FH on MC_v1).
   - **`SC05` (Linear-chain BIO CRF)** and **`SC12` (Lodhi gap-decayed SSK)** beat their respective zero-transition and contiguous-ngram ablations in standalone AUROC across **all 4 suites** (`SC05`: `+0.024` to `+0.076`; `SC12`: `+0.010` to `+0.104`), while `SC12_composed` ties for top S02 pair accuracy (`7/52`).
   - **Root cause of persistent benign-negation false holds (`50%–90%` FRR on S02 / `MC_v1`)**: Because `sgd_train/fit` lacks benign-negation unchanged controls (*"No other changes, go ahead"*), an L2-linear combiner fitted strictly on SGD OOF assigns overwhelming weight to the frozen `E03` char-n-gram negation margin (`"no"`, `"not"`). Even when `SC02`/`SC03`/`SC04` cleanly flag benign/terminated scope, linear SGD-only composition cannot override E03's lexical veto without non-SGD or contrastive benign-negation supervision.

4. **Falsified Mechanisms (`SC01`, `SC02`, `SC08`) & Partial-Fidelity Disclosure (`SC04`)**:
   - `SC01` (Aho-Corasick) lost to unigram overlap on TM3 applicable (`+0/-4`) and trailed `B2c`.
   - `SC02` (NegEx) collapsed identically (`+0/-0`) to unscoped negation after SGD linear composition because SGD lacks `[PSEU]` allow examples.
   - `SC08` (Monge-Elkan) trailed `B2c` and symmetric Jaccard ablation when composed (`95.8%` TM3, `49.0%` S02, `59.2%` MC_v1).
   - `SC04` (Dependency-tree scope, partial fidelity rule-based parser without pretrained UD neural parser) lifted `MC_v1` (`23/60`) over `B2c` (`20/60`) but lost to flat windows on TM3 (`92.7%` vs `95.5%`) — confirming rule-based parsing fragility on spoken dialogues.
