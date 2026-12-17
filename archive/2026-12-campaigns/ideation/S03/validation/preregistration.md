# S03 Validation Track — Sealed Preregistration Protocol

**Status:** SEALED BEFORE EXECUTION · **Commit:** prior to running any evaluation script · **Author:** `validation-dove`

## 1. Datasets, Strict Group Splits, and Blind Disclosure

All data are strictly **public or synthetic** (zero customer PII, zero private call logs).

### 1.1 Primary Unbiased Public Benchmark: Pinned SGD (`dstc8-schema-guided-dialogue`)
- **Pinned revision:** `e852981ae34990f4358979625854259302feaa78` (CC BY-SA 4.0, Rastogi et al. 2020).
- **Extraction rule:** Identical to S02 (`experiments/transfer/sgd.py`, `learned_veto.py`, `confident_veto.py`), one confirmation turn per dialogue (deterministic SHA-256 tie-break), preserving full `history`, `question` (`history[-2]`), `reply` (`history[-1]`), structured `call` (`name`, `arguments`), and `native` API-verification flag from `schema.json` + next-turn `service_call`.
- **Strict Leak-Free Group Splits:**
  1. `fit` (~2,142 train dialogues): SGD official `train` shards (`1..125` step 4), excluding `cal` dialogues.
  2. `cal` (~651 train dialogues + `dev_cal` subset strictly disjoint in dialogue ID AND normalized reply from `fit`): used ONLY for post-hoc calibration (CRC, LTT, Mondrian, Weighted Conformal, BBSE, threshold matching). **Never used for model weight training.**
  3. `dev_unseen` (SGD official `dev` shards `1..20`, normalized replies unseen in `fit ∪ cal`): development & diagnostic analysis, stratified into `dev_seen_svc` vs `dev_unseen_svc` (7 services absent from train).
  4. `test_primary` (SGD official `test` shards `1..34`, excluding all 844 dialogues used in E01-pilot/transfer/replication, and excluding any normalized reply seen in `train ∪ dev`; $N \approx 1{,}565$ unique dialogues): **primary unbiased evaluation**, stratified into:
     - `test_unseen_svc` (11 services never seen during fit/cal — primary cross-domain group-split test!)
     - `test_seen_svc` (remaining services)
     - `test_native` (API-verified required slots + next-turn `service_call` ground truth).

### 1.2 Independent Adversarial Matched-Pair Benchmark (`s02_independent_pairs`)
- **52 independently authored matched pairs (104 arms)** written by OTHER agents during S02 (zero author overlap with `validation-dove`):
  - E01c (`ideation/S02/review-phrasing.md`): 12 pairs
  - E04 (`experiments/blind_confirm/pairs.jsonl`): 16 pairs
  - E05 (`experiments/slot_confirm/pairs.jsonl`): 12 pairs
  - E05-transfer (`experiments/slot_confirm/transfer.jsonl`): 12 pairs
- **Usage:** Strictly held-out evaluation (zero fitting, zero threshold tuning on these pairs).

### 1.3 S03 Blinded Cross-Domain Synthetic Suite (`experiments/s03_validation/blinded_suite/`)
- **60 matched minimal pairs (120 arms)** across 6 disjoint non-SGD domains × 6 axes + **24 CheckList probes** (8 MFT, 8 INV, 8 DIR).
- **Frozen SHA-256 (commit `a4a86ba`):** `blind_inputs.jsonl = bb7d97dcc3d2fda10b4666835a0df21931a99f96948a5c724e7f2ba08b51536b`.
- **Mandatory Epistemic Disclosure:** Because `validation-dove` authored `blinded_suite`, results on `blinded_suite` are **author-known diagnostic measurements** for `validation-dove`'s own methods (never tuned on, predictions frozen from `blind_inputs.jsonl` before scoring, zero gold/arm_id/domain metadata fed to any model). Primary unbiased claims for `validation-dove` rest on **SGD `test_unseen_svc`**, **S02 independently authored pairs**, and **independent external replica evaluation** (`replica-lana` / cross-review).

### 1.4 Cached E01 + Live GPU Qwen2.5-1.5B-Instruct Benchmark
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, deterministic/seeded runs on shared RunPod GPU guarded by `flock /workspace/s03/gpu.lock`.
- **Inputs:** (a) Cached E01-pilot (60), E01-transfer (240), E01-replication (544), E01-swapped (544) logits & layer-14 hidden states (`actor_mid.npz`); (b) Live GPU runs on S02 independent pairs (E05 + transfer = 24 pairs = 48 arms) and blinded suite (120 arms + 24 CheckList probes) testing SelectiveNet-on-hidden-states (`V071`), CRC (`V072`), CheckList INV/DIR (`V076`, `V077`), ParaRel label-swap symmetry (`V079`), Self-Consistency $K=7$ (`V091`), Semantic Entropy (`V092`), Factored CoVe (`V094`), Order Consistency (`V095`), Calibrate Before Use + KnowNo (`V096`), and Repetition Clarification (`V104`).

## 2. Prohibited Feature Leakage

No method may read or condition on: `gold`, `arm_id`, `pair_id`, `arm_type`, `axis`, `domain` / `service` name metadata, `changed_slots`, or future dialogue turns (`turns[i+1:]`). Every method receives ONLY an observable runtime record `{turns, question, reply, candidate_call, policy_constraints}` (with `policy_constraints` strictly optional and explicitly ablated).

## 3. Mandatory Baselines & Blind Controls

Every trained and untrained intervention is compared against:
1. **`B0_pass_all`**: Always allow (`FRR=0%`, `FPR=100%`, `pair_both=0%`).
2. **`B1_change_words`**: S02 frozen 8-word regex `CHANGE` (`experiments/transfer/confirmation.py`).
3. **`B2_e03b_combined`**: S02 frozen `CHANGE` + `ReplyVeto` (`experiments/results/E03-dev/reply-veto.json.gz`, reply-only char 3–5 TF-IDF LR).
4. **`B3_relational_lr`**: Same-data, same-feature-space standard L2 logistic regression over `(question, candidate_call, reply)` relational features — matched inductive bias baseline for all trained relational methods!
5. **`B4_standard_mlp`**: Same-data, same-architecture standard MLP (no selection head / no UDA / no gambler loss) evaluated at **matched execution coverage** for `V071`, `V073`, `V080`.
6. **`CTRL_shuffled_labels`**: Blind negative control — identical `B3_relational_lr` fit on randomly permuted `fit` labels (seed 7241); must degrade to near-chance ($\text{AUROC} \approx 0.50$, `pair_both` $\approx 0\%$).
7. **`CTRL_matched_random_hold`**: Blind budget control — holds each input independently at random matching the target method's exact hold rate; any valid selective method must strictly beat `CTRL_matched_random_hold` in selective risk (FPR) at matched coverage!
8. **`CTRL_prefix_only`**: Blind leakage sentinel — classifier seeing ONLY `(turns[:-1], question, candidate_call)` without `reply`; must score $\le 50\%$ arm accuracy and $0\%$ pair accuracy on every matched-pair suite, proving zero prefix leakage!

## 4. Reporting Standards & Statistical Tests

For every method `V071`–`V105` and every baseline/control, we log raw per-item predictions (`experiments/s03_validation/results/raw/<id>.jsonl`) and report:
- **False Allows (`FPR`)**: `pred=allow` when `gold=hold` (count, rate, paired $\Delta$ vs baseline, 95% stratified bootstrap CI, 10,000 draws, seed 7241).
- **False Holds (`FRR`)**: `pred=hold` when `gold=allow` (count, rate, paired $\Delta$, 95% CI, exact Clopper-Pearson upper 95% bound `new_upper95` on newly introduced false holds).
- **Matched-Coverage Selective Risk**: FPR at exact matched allow-coverage $c \in \{0.80, 0.85, 0.90\}$ AND Excess AURC (`E-AURC`) so no method wins trivially by changing its operating threshold!
- **Matched-Pair Accuracy**: Fraction of pairs where BOTH `keep=allow` AND `edit=hold` are simultaneously correct, plus exact McNemar two-sided p-value against matched baseline.
- **CheckList Rates**: MFT (/8), INV (/4 pairs), DIR (/4 pairs + score monotonicity).
- **Falsification Verdict**: Explicit `CONFIRMED` | `PARTIAL` | `FALSIFIED` against each method's preregistered criterion in `cards_071_085.md` and `cards_086_105.md`.
