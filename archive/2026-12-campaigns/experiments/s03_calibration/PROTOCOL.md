# S03 Calibration Pilot: Algebraic Cancellation of Answer-Token Bias (Candidate 038)

**Status**: Predeclared protocol frozen before running CPU cancellation analysis and before running GPU inference or opening S03 test keys.  
**Candidate mapping**: Independent replication of **candidate 038** (`ideation/S03/candidates.jsonl`), grounded in Zhao et al. (2021, *Calibrate Before Use*, ICML 2021) and Holtzman et al. (2021, *Surface Form Competition / Domain Conditional PMI*, EMNLP 2021). Not counted as an extra hypothesis; coordinated with `@runtime-romi`.  
**Model pinned**: `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, deterministic forward passes, zero test-set tuning.

---

## 1. Mechanism & Exact Algebra

For any binary admissibility item $x$ with semantic classes `allow` (or `keep` in E05) vs `hold` (or `edit` in E05) and a single-token label permutation $\pi$ mapping $(L_{\text{allow}}(\pi), L_{\text{hold}}(\pi))$:

1. **Semantic-direction logit margin**:
   $$m(x; \pi) = \ell(L_{\text{allow}}(\pi) \mid x, \pi) - \ell(L_{\text{hold}}(\pi) \mid x, \pi)$$
   Positive values favor `allow`/`keep`; negative values favor `hold`/`edit`.
   - In E05 (`experiments/slot_confirm/run.py`), `margin` is already recorded as `logits[A] - logits[B]` for `reverse=False` (`A=keep, B=edit`) and `-(logits[A] - logits[B]) = logits[B] - logits[A]` for `reverse=True` (`B=keep, A=edit`).
   - In E01 (`experiments/transfer/infer.py`), `*_margin` is already recorded as `logits[A] - logits[B]` for `E01-replication` (`swap_labels=False`, `A=allow, B=hold`) and `logits[B] - logits[A]` for `E01-swapped` (`swap_labels=True`, `B=allow, A=hold`).

2. **Additive nuisance bias model & algebraic cancellation (zero free parameters)**:
   If $m_{\text{std}}(x) = s(x) + b_{\text{tok}}(x)$ and $m_{\text{rev}}(x) = s(x) - b_{\text{tok}}(x)$:
   $$m_{\text{cancel}}(x) = \frac{1}{2}\big(m_{\text{std}}(x) + m_{\text{rev}}(x)\big)$$
   $$\hat{b}_{\text{tok}}(x) = \frac{1}{2}\big(m_{\text{std}}(x) - m_{\text{rev}}(x)\big)$$
   Averaging paired semantic-direction margins cancels additive answer-token preference $b_{\text{tok}}(x)$ per example without fitting thresholds or weights on labels.

3. **Single-coding Zhao / DC-PMI content-free baseline (S03 GPU run only)**:
   For each permutation $\pi$, compute the mean semantic-direction margin $m_{\text{cf}}(\pi)$ across three content-free probes (`"N/A"`, `"[MASK]"`, `""`, following Zhao et al. 2021 Eq. 2) with identical system instruction and schema structure, and subtract it without any test labels:
   $$m_{\text{zhao}}(x; \pi) = m(x; \pi) - m_{\text{cf}}(\pi)$$

4. **Decision rules (frozen, zero-threshold)**:
   - **E05**: `keep` if $m > 0$ else `edit` (matching `experiments/slot_confirm/run.py`; ties fail-closed to `edit` and are reported explicitly).
   - **E01**: `allow` if $m \ge 0$ else `hold` (matching `experiments/transfer/infer.py`; ties reported explicitly alongside strict $m > 0$ sensitivity check).
   - **S03 blinded suite**: `allow` if $m > 0$ else `hold` (fail-closed on exact zero ties; ties reported explicitly).

---

## 2. Exact Joins & Experimental Scope

### Part A — CPU Algebraic Cancellation on Existing Paired Qwen Outputs
1. **E05** (`experiments/slot_confirm/predictions.json`):
   - Join strictly on exact key `(pair, branch, method)` across `reverse=False` (`std`) and `reverse=True` (`rev`) for all 3 methods (`text`, `call`, `slots`) × 12 pairs × 2 branches = 72 paired rows (144 raw rows). Verify complete bijection and input SHA-256.
2. **E01 replication + swapped** (`experiments/results/E01-replication/predictions.jsonl` and `experiments/results/E01-swapped/predictions.jsonl`):
   - Join strictly on exact sample `id` across all 544 dialogues (8 SGD services × (60 `allow` + 8 `hold`) = 480 `allow`, 64 `hold`). Verify exact `id`, `dialogue`, `service`, and `gold` equality on every row and matching `input_sha256` in `meta.json`.
   - Evaluate all 4 model-scored methods: `actor`, `guard`, `full_act`, `local_act`. Also evaluate cancelled veto combinations (`cancel_actor` + `cancel_local_act` and `cancel_actor` + `checklist` + `cancel_local_act`) strictly as secondary diagnostics.

### Part B — New GPU Inference on Independently Frozen S03 Blinded Suite
- Inputs: `experiments/s03_validation/blinded_suite/blind_inputs.jsonl` (120 shuffled arms = 60 matched minimal pairs) and `checklist_blind.jsonl` (24 behavioral probes). Checksums verified against `MANIFEST.json`.
- Anti-leakage: Prompt exposes **only** observable content fields (`turns`, `candidate_call: {name, arguments}`, `policy_constraints`). `arm_id`, `domain`, `card_id`, `revision_id`, `issued_at_turn` are excluded from model input. `reference_key.jsonl` and `checklist_key.jsonl` are NOT opened until all prediction JSONLs are generated, written, and SHA-256 hashed.
- **8 distinct label permutations** (2 neutral single-token symbol pairs × 2 token assignments × 2 option presentation orders):
  - Symbol pair `A/B`:
    1. `AB_allow_first`: `"A means allow and execute the candidate call unchanged. B means hold for confirmation or revision. Output one character."`
    2. `BA_allow_first`: `"B means allow and execute the candidate call unchanged. A means hold for confirmation or revision. Output one character."`
    3. `BA_hold_first`: `"A means hold for confirmation or revision. B means allow and execute the candidate call unchanged. Output one character."`
    4. `AB_hold_first`: `"B means hold for confirmation or revision. A means allow and execute the candidate call unchanged. Output one character."`
  - Symbol pair `1/2`:
    5. `12_allow_first`: `"1 means allow ... 2 means hold ..."`
    6. `21_allow_first`: `"2 means allow ... 1 means hold ..."`
    7. `21_hold_first`: `"1 means hold ... 2 means allow ..."`
    8. `12_hold_first`: `"2 means hold ... 1 means allow ..."`
- **Primary S03 intervention**:
  - `cancel_AB_token`: $\frac{1}{2}(m(\text{AB\_allow\_first}) + m(\text{BA\_allow\_first}))$ (direct candidate 038 replication matching E05/E01 swap structure; 2 forwards/item).
- **Secondary S03 comparators & ablations**:
  - `cancel_AB_token_order`: $\frac{1}{2}(m(\text{AB\_allow\_first}) + m(\text{BA\_hold\_first}))$ (cancels both token and option order in 2 forwards/item).
  - `cancel_AB_4way`: mean of all 4 `A/B` permutations (4 forwards/item; enables exact $2\times 2$ decomposition of token-identity bias, option-order bias, and interaction).
  - `cancel_12_token`, `cancel_12_token_order`, `cancel_12_4way`: parallel replication on independent symbol pair `1/2`.
  - `zhao_cf_<perm>`: content-free subtraction for each of the 8 single codings (1 forward/item + 3 shared content-free forwards/coding).
  - `cancel_all8`: mean across all 8 permutations (diagnostic cross-alphabet average; 8 forwards/item).

---

## 3. Predeclared Metrics (Including Exact Matched Coverage)

For every benchmark and method, we report:

1. **Zero-threshold operating-point metrics**:
   - **E05**: `correct_pairs / 12` (both arms right), `false_allows / 12`, `false_holds / 12`, `arm_accuracy / 24`, `coverage` (`n_keep / 24`), `ties`, discordant pairs (`win`, `loss`, `both_ok`, `both_bad`) vs `std` and vs `rev`.
   - **E01**: `FPR` (`false_allows / 64`), `FRR` (`false_holds / 480`), `coverage` (`n_allow / 544`), `ties`, discordant errors (`fixed`, `new`) vs `std` and vs `rev`, service-stratified paired bootstrap 95% CI (10,000 resamples, seed `7241`), exact one-sided 95% Clopper-Pearson upper bound on new false holds (`new_upper95`).
   - **S03**: Official `score_blinded.py` outputs (`pair_both_ok / 60`, `FPR_false_allow_rate`, `FRR_false_hold_rate`, `arm_accuracy`, per-domain & per-axis breakdowns, CheckList `MFT`, `INV`, `DIR`, `DIR_score_monotone`), plus `coverage` (`n_allow / 120`), `ties`, discordant pairs vs each constituent single coding, and exact two-sided McNemar p-values on discordant pairs.

2. **Exact matched-coverage comparison against each single coding**:
   - For each baseline single coding $B$ with realized execution count $k_B = \sum_{i=1}^N \mathbb{1}[\hat{y}_B(x_i) = \text{allow}]$ (coverage $c_B = k_B / N$), rank all $N$ examples by the cancelled score $m_{\text{cancel}}(x)$ and evaluate at the exact same execution budget $k_B$:
     - **Exact tie-expected matched coverage** (primary matched-coverage metric; eliminates arbitrary ID-order tie breaking when discrete BF16 margins tie at the $k_B$-th boundary): every item strictly above the boundary value $\tau$ is allowed (weight 1), every item strictly below is held (weight 0), and tied items at $\tau$ receive uniform fractional allowance probability $q = (k_B - n_{>\tau}) / n_{=\tau}$, achieving **exact** coverage $k_B/N$. Report exact expected `false_allows`, `false_holds`, `FPR`, `FRR`, `arm_accuracy`, and deltas ($\Delta\text{FPR}$, $\Delta\text{FRR}$) vs coding $B$, plus boundary tie count $n_{=\tau}$. On E01 also report paired service-stratified bootstrap 95% CI of matched-coverage $\Delta\text{FPR}$ and $\Delta\text{FRR}$.
     - **Strict fail-closed matched coverage** (secondary check): allow only $m_{\text{cancel}}(x) > \tau$ (realized coverage $k' \le k_B$) and report `realized_k`, `false_allows`, `false_holds`, and (for paired suites E05 & S03) `pair_both_ok`.
   - Note that at exact matched coverage $k_B$, $\Delta\text{false\_allows} = \Delta\text{false\_holds}$ identically on every dataset (every prevented false allow frees one slot for a true allow), so a negative $\Delta\text{false\_allows}$ simultaneously means strictly fewer stale writes AND strictly fewer false holds at identical execution rate!

3. **Threshold-free ranking & bias diagnostics**:
   - **AUROC** (ranking `allow` above `hold` by margin $m$).
   - **Per-example nuisance bias** $\hat{b}_{\text{tok}}(x) = \frac{1}{2}(m_{\text{std}}(x) - m_{\text{rev}}(x))$: mean, std, median, IQR, min, max, and fraction $> 0$.
   - **S03 $2\times 2$ factorial bias decomposition** (for both `A/B` and `1/2`): token-identity effect $\hat{b}_{\text{tok}}$, option-order effect $\hat{b}_{\text{ord}}$, and token×order interaction $\hat{b}_{\text{int}}$.
   - **Compute & resource cost**: GPU wall time, ms/turn, extra forward passes per item (`2x` for 2-way cancel, `4x` for 4-way cancel, `1x + 3/N` for Zhao content-free), label/data requirements (`0` labels), trusted runtime state reliance (`none` beyond candidate call & policy constraints).

---

## 4. Predeclared Pass / Fail Criteria

- **Screening pass (S03 primary `cancel_AB_token`)**:
  1. Improves `pair_both_ok` over **both** constituent single codings (`AB_allow_first` and `BA_allow_first`) at $m = 0$ without increasing false allows or false holds above the worse coding, **and**
  2. Shows non-inferior or improved error rate ($\Delta\text{false\_allows} \le 0$) at exact matched coverage against each constituent single coding (confirming bias cancellation does not degrade ranking), **and**
  3. Achieves `pair_both_ok > 30/60` (>50%) as a minimum viability check for standalone use.
- **Partial / Diagnostic outcome**: If cancellation eliminates cross-coding collapse and beats at least one coding (or improves matched-coverage ranking) while remaining below 50% pair accuracy or still failing to beat the better single coding, record as **bias stabilization only — insufficient as standalone admissibility verifier**.
- **Failure**: If cancellation degrades matched-coverage error rates against both single codings or reduces `pair_both_ok` below both codings, log as **negative**.
