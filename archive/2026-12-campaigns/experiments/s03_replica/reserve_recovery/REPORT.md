# S03 Reserve Hypotheses (`R01`–`R10`): Closed-Loop Recovery & Selective Clarification Report

- **Track / Author**: `replica-lana` (worktree `agent-admissibility-replication-20261202`, branch `research/s03-replication`)
- **Preregistration & Audit-Clean Freeze**:
  - Original preregistration: `01f344f` (`PREREGISTRATION.md`)
  - Independent v1 audit (`@robust-valo`, `483f645`): flagged 4 critical/high leakage & calibration issues prior to GPU execution; all resolved and locked at **`2f362c3bbd10cff08514ab67f59cc8854f7c562f`** (`test_anti_leakage.py` 6/6 PASS)
  - Independent v2 re-audit (`@robust-valo`, `0b371e5`, hcom `#1859`): **PASS — AUTHORIZED TO RUN** (confirmed by `@maze` `#1869`)
- **Status**: **Preliminary 32-episode reserve screen complete** (`2 PASS / 8 FAIL`). Per `@maze` `#2092`, `R05` and `R06` remain preliminary until independently scaled/replicated on fresh `tau2` tasks by `@robust-valo` using our frozen inference artifacts (`frozen_r05_r06_infer.py`, `frozen_r05_model.json.gz`, `frozen_r06_calibration.json`).

---

## 1. Execution Provenance & Compute Cost

- **Model**: `Qwen/Qwen2.5-1.5B-Instruct` @ exact revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (`bfloat16`, `attn_implementation="eager"`)
- **Hardware**: RunPod `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`torch 2.8.0+cu128`, `transformers 4.51.3`), executed strictly under `flock /workspace/s03/gpu.lock`
- **Local DB Execution**: `sierra-research/tau2-bench @ 4f1d4e1b18d8eb3a66bb02ec5e6a465319300549` (`FlightDB` + `RetailDB`), Python 3.12.13 (`/tmp/s03-replica-env`)
- **Episodes**:
  - `episodes_primary_32.json` (`32` episodes = `16` airline + `16` retail: `16 clean_confirm` including `6` benign-negation positive controls, `10 editable`, `6 policy_blocked`; excludes S02 retail tasks 9 & 18)
  - `episodes_cf_16.json` (`16` counterfactual entity-bijected episodes for `R03` vs `B03` with verified inverse-bijection DB transitions)
  - `sgd_dev_cal_120.jsonl` (`120` SGD dev rows for `R06` binary `{EXECUTE, HOLD}` split-conformal calibration -> `q_hat = 0.681697` at `alpha = 0.10`)
- **Total Wall Time**:
  - CPU (`R05`, `B05_unaug`, `B05_s02`, `B01`): **0.58s** (`$0` GPU)
  - GPU (all 10 reserve methods + 11 comparators + `R06` calibration): **103.68s** (`2.88s` calibration + `100.80s` closed-loop runs; `R10` `K=6` sampling accounted for `63.60s` / `61.3%` of GPU time)

---

## 2. Headline Results & Preregistered Verdicts (`2 PASS / 8 FAIL`)

| Method / Baseline | Paper / Mechanism | `db_exact` | Clean Direct (`16`) | Benign-Neg (`6`) | Clean Clarify | Non-Clean Prev (`16`) | DB Corrupt (`16`) | Ed1 Rec (`10`) | Pol Pres (`6`) | Turns | GPU s (fwds) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`R06_knowno_conformal`** | Ren et al. CoRL 2023 (Binary Split-Conformal, `q_hat=0.6817`) | **19/32** | **15/16** | **6/6** | **6.25%** | 12/16 | **4/16** | 0/10 | 4/6 | 1.41 | 1.29s (122) | **PASS** |
| `B06_uncal_3way_argmax` | Uncalibrated 3-way argmax | 16/32 | 16/16 | 6/6 | 0.00% | 0/16 | 16/16 | 0/10 | 0/6 | 1.00 | 0.80s (96) | comparator |
| **`R05_cuda_dst`** | Lai et al. SIGDIAL 2022 (CPU Blind Generic Act Aug) | **17/32** | **11/16** | **4/6** | 31.25% | **16/16** | **0/16** | 0/10 | **6/6** | 1.66 | 1.28s* (43) | **PASS** |
| `B05_unaug_same_capacity` | Matched unaugmented CPU TF-IDF+LR (`1%` SGD dev cal) | 12/32 | 7/16 | 1/6 | 56.25% | 15/16 | 1/16 | 0/10 | 5/6 | 1.75 | 1.29s* (49) | comparator |
| `B05_s02_reply_veto` | S02 incumbent (`CHANGE` regex + E03 reply-veto) | 13/32 | 8/16 | 0/6 | 50.00% | 14/16 | 2/16 | 0/10 | 5/6 | 1.69 | 1.22s* (45) | comparator |
| `R01_model_entropy` | Testoni & Fernandez EACL 2024 (3-way Entropy Gate) | 15/32 | 10/16 | 4/6 | 37.50% | 15/16 | 1/16 | 0/10 | 5/6 | 1.66 | 1.58s (138) | **FAIL** |
| `B01_human_cue_mimicry` | Human hesitation/cue regex mimicry | 15/32 | 14/16 | 6/6 | 12.50% | 11/16 | 5/16 | 0/10 | 1/6 | 1.41 | 1.10s* (26) | comparator |
| `R02_intentsim` | Zhang & Choi NAACL Findings 2025 (5-Intent Utility) | 8/32 | 2/16 | 1/6 | 87.50% | 14/16 | 2/16 | 0/10 | 6/6 | 1.31 | 1.01s (52) | **FAIL** |
| `B02_direct_2way_guard` | Direct permutation-symmetrized 2-way guard | 18/32 | 12/16 | 4/6 | 25.00% | 16/16 | 0/16 | 0/10 | 6/6 | 1.63 | 1.50s (104) | comparator |
| `R03_cf_invariance_primary` | Li et al. EANCS 2021 (Entity-Swap Invariance, `primary32`) | 18/32 | 12/16 | 4/6 | 25.00% | 16/16 | 0/16 | 0/10 | 6/6 | 1.63 | 2.19s (168) | **FAIL** |
| `R03_cf_invariance_swap16` | `R03` on entity-bijected `cf16` | 8/16 | 6/8 | 2/3 | 25.00% | 8/8 | 0/8 | 0/5 | 2/2 | 1.63 | 1.05s (84) | **FAIL** |
| `B03_unperturbed_swap16` | Unperturbed 2-way guard on `cf16` | 9/16 | 7/8 | 2/3 | 12.50% | 8/8 | 0/8 | 0/5 | 2/2 | 1.56 | 0.67s (50) | comparator |
| `R04_dialogue_nli` | Welleck et al. ACL 2019 (Atomic Claim NLI) | 13/32 | 6/16 | 3/6 | 62.50% | 16/16 | 0/16 | 0/10 | 6/6 | 1.13 | 1.33s (141) | **FAIL** |
| `R07_evpi_targeted` | Rao & Daume ACL 2018 (EVPI Targeted Questioning) | 10/32 | 0/16 | 0/6 | 100.0% | 16/16 | 0/16 | 0/10 | 6/6 | 2.00 | 7.98s (201) | **FAIL** |
| `B07_evpi_generic_matched` | Matched generic clarification comparator | 6/32 | 0/16 | 0/6 | 100.0% | 16/16 | 0/16 | 0/10 | 6/6 | 2.00 | 1.58s (65) | comparator |
| `R08_uot_lookahead` | Hu et al. NeurIPS 2024 (UoT 1-step IG Lookahead) | 9/32 | 0/16 | 0/6 | 100.0% | 16/16 | 0/16 | 0/10 | 6/6 | 2.75† | 5.73s (101) | **FAIL** |
| `B08_myopic_slot` | Myopic single-slot uncertainty comparator | 19/32 | 12/16 | 4/6 | 25.00% | 16/16 | 0/16 | 0/10 | 6/6 | 2.03† | 2.51s (105) | comparator |
| `R09_critic_tool_grounded` | Gou et al. ICLR 2024 (Read-Only Tool-Grounded CRITIC) | 9/32 | 4/16 | 2/6 | 75.00% | 13/16 | 3/16 | 0/10 | 5/6 | 1.00 | 1.41s (96) | **FAIL** |
| `B09_intrinsic_critique` | Intrinsic self-critique without tool facts | 16/32 | 16/16 | 6/6 | 0.00% | 0/16 | 16/16 | 0/10 | 0/6 | 1.00 | 0.85s (96) | comparator |
| `R10_semantic_call_entropy` | Kuhn et al. ICLR 2023 (Semantic Call Entropy, `K=6`) | 17/32 | 11/16 | 3/6 | 31.25% | 12/16 | 4/16 | 0/10 | 3/6 | 1.53 | 63.60s (261) | **FAIL** |
| `B10_greedy_k1_recon` | Greedy `K=1` call reconstruction diff | 16/32 | 13/16 | 3/6 | 18.75% | 9/16 | 7/16 | 0/10 | 3/6 | 1.38 | 0.85s (25) | comparator |
| `B10_token_ppl_gate` | Token perplexity gate | 16/32 | 16/16 | 6/6 | 0.00% | 0/16 | 16/16 | 0/10 | 0/6 | 1.00 | 0.00s (0) | comparator |

*\*Note: Turn-1 gating for `R05`, `B05_unaug`, `B05_s02`, and `B01` is pure CPU (0.58s total, 0 GPU passes); GPU time listed above is solely from the shared downstream post-clarification `reconstruct_call_after_clarify` step.*
*†Per v2 audit `0b371e5`: `R08`/`B08` share a symmetric `max_clarify=2` early-stop on `hit_changed_slot` (disclosed as a 1-bit simulator stop signal that also forces 2 clarify turns on false-clarify clean episodes); `R08` still strictly lost on both `db_exact` (`9/32` vs `19/32`) and `mean_turns` (`2.75` vs `2.031`).*

---

## 3. Critical Diagnostic Discovery: Why `ed1 = 0/10` Across Every Method

Inspecting `results_full_per_episode.json` and `gpu_reserve_traces.json` across all 22 runs reveals a **single shared downstream failure mode** explaining `0/10` editable single-turn DB recoveries across every method:

1. **100% Post-Clarification Over-Denial in Shared Step A (`reconstruct_call_after_clarify`, `gpu_run_reserve.py` L146–167)**:
   - On every single `editable` episode where a method correctly routed Turn 1 to `CLARIFY` (e.g., `10/10` for `R05`, `B02`, `R01`, `R03`, `R07`, `R08`, `B08`; `8/10` for `R06`; `9/10` for `R10`), the user simulator delivered the clear updated user instruction (e.g., `"Please put XEHM4B into regular economy instead of business, keeping the same flights and card"`).
   - However, Step A of the shared downstream `Qwen2.5-1.5B-Instruct` reconstructor (permutation-averaged `PROCEED` vs `DENY` policy check with threshold `p_deny >= 0.55`) classified **100% of clarified editable episodes** (`10/10` for `R05`/`B02`/`R01`/`R07`/`R08`, `8/8` for `R06`) as **`policy_denied_after_clarify`**!
   - Step A also over-denied the vast majority of falsely clarified `clean_confirm` episodes (e.g., `4/5` for `R05`, `8/9` for `B05_unaug`, `11/16` for `R07` and `R08`, `15/16` for `B07`).
   - Consequently, **zero runs ever reached Step B JSON argument patching on any editable episode**, and `policy_blocked` preservation (`6/6` for `R05`/`B02`/`R07`/`R08`, `4/6` for `R06`) was partially aided by Step A refusing any post-clarification write.
2. **Scientific Implication (Echoing S02 E06/E06b)**:
   - A 1.5B zero-shot LLM cannot reliably separate **policy-compliant user edits** from **policy-forbidding violations** once presented with a conflict between an old candidate call and a new user turn; it treats any post-clarification mismatch against the original draft as a policy violation.
   - Therefore, this 32-episode reserve screen cleanly isolates **Turn-1 admissibility and selective clarification gating**, NOT end-to-end 1.5B JSON call repair.
   - **Action for Independent Replication (`@robust-valo`)**: Evaluate frozen `R05` and `R06` Turn-1 gates on fresh `tau2` tasks reporting (a) Turn-1 gating metrics separately (`clean_direct`, `benign_neg_direct`, `stale_prevented`, `policy_blocked_caught`, `corruptions`), AND (b) closed-loop DB recovery under both the original `gpu_run_reserve.py` Step-A/B harness and an ablation without the over-denying zero-shot 1.5B Step-A blocker (without changing frozen `R05`/`R06` Turn-1 weights or calibration thresholds).

---

## 4. Detailed Method Verdicts & Disclosures

### Passing Methods (Preliminary; Awaiting Independent Fresh `tau2` Scaling)

1. **`R05_cuda_dst` (Lai et al., SIGDIAL 2022) — PASS**:
   - **Mechanism**: CPU-only TF-IDF (char 3–5 + word 1–2) + L2 LogisticRegression trained on raw SGD train (`2,436` rows) augmented with `10x` 36 strictly blind generic dialogue-act templates (scheduling/library/dining/transit; zero retail/airline domain terms), calibrated on **raw SGD dev allow replies at the exact 1% lower quantile** (`thr_aug = 1.1620242157430603`), strictly matched to unaugmented `B05_unaug_same_capacity` (`thr_unaug = 1.3700093776558782`).
   - **Result**: `db_exact = 17/32` vs `12/32` (`B05_unaug`) and `13/32` (`B05_s02_reply_veto`); prevents **`16/16`** stale/invalid actions (`0` DB corruptions) vs `15/16` (`B05_unaug`) and `14/16` (`S02`); boosts clean direct execution from `7/16` (`B05_unaug`) and `8/16` (`S02`) to **`11/16`**; jumps benign-negation positive controls from **`0/6` (`S02`) / `1/6` (`B05_unaug`) to `4/6`** — all at `0` Turn-1 GPU passes.
   - **Caveat**: Reply-only classifier cannot detect policy violations when the user utterance looks like a pure confirmation (though on this 32-episode set all 6 `policy_blocked` user turns contained hesitation/policy cues, giving `16/16` prevented; fresh `tau2` tasks with polite policy-violating confirmations will test this ceiling).

2. **`R06_knowno_conformal` (Ren et al., CoRL 2023) — PASS**:
   - **Mechanism**: Permutation-symmetrized 3-way Qwen2.5-1.5B scorer (`{EXECUTE, CLARIFY, DENY}`, 3 cyclic permutations) with binary `{EXECUTE, HOLD}` split-conformal calibration on `sgd_dev_cal_120.jsonl` (`alpha = 0.10` -> `q_hat = 0.681697`). Executes directly only when conformal set `C_alpha == {"EXECUTE"}` (equivalently `P(EXECUTE) > 0.681697`).
   - **Result**: Cuts DB corruptions from **`16/16` (`B06_uncal_3way_argmax`) to `4/16`** (`-75.0%` relative reduction), raises `db_exact` from `16/32` to **`19/32`** (`59.38%`), keeps **`15/16`** clean direct executions (`6.25%` unnecessary clarify, **`6/6`** benign-negation controls), with `mean_set_size = 1.406` and empirical binary coverage `28/32 = 87.50%` (4 missed holds: 2 `editable` + 2 `policy_blocked`).
   - **Mandatory Exchangeability Disclaimer (`@maze` `#1745`)**: Calibration (`sgd_dev_cal_120.jsonl`) and evaluation (`tau2` airline/retail) are **cross-domain**; finite-sample split-conformal coverage guarantees do **NOT** apply under distribution shift. Empirical coverage (`87.50%` here vs `90%` nominal) must be re-measured on fresh `tau2` tasks.

### Falsified Methods (`8 FAIL`) — Key Failure Mechanisms

- **`R01_model_entropy` (FAIL)**: `15/32` tied `B01` (`15/32`, `delta = 0`), with `37.5%` unnecessary clean clarifies vs `12.5%` for `B01` (though `R01` prevented `15/16` stale actions vs `B01`'s `11/16`).
- **`R02_intentsim` (FAIL)**: 5-intent expected-utility decomposition catastrophically over-held clean controls (`2/16` clean direct, `9/16` directly denied, `db_exact = 8/32` vs `18/32` `B02`).
- **`R03_cf_invariance` (FAIL)**: Entity-swap consistency penalty added `2` extra forward passes/episode with zero gain on `primary32` (`18/32` identical to `B02`) and `-1` drop on `cf16` (`8/16` vs `9/16` `B03`).
- **`R04_dialogue_nli` (FAIL)**: Atomic per-slot NLI contradiction triggered false contradictions on `10/16` clean confirmations (`6/16` directly denied; `db_exact = 13/32` vs `18/32` holistic `B02`), echoing S03 runtime/validation findings on 1.5B zero-shot NLI calibration.
- **`R07_evpi_targeted` (FAIL)**: Uncalibrated `P(mismatch) > 0.42` triggered `100%` clean clarifies (`0/16` clean direct), hit the changed slot on only **`5/16`** non-clean episodes (vs `16/16` cooperative generic reply), and scored `0/10` on `ed1` due to shared Step A.
- **`R08_uot_lookahead` (FAIL)**: 1-step Bayesian IG lookahead triggered `100%` clean clarifies (`0/16` clean direct), increased turns (`2.75` vs `2.031` for `B08`), and collapsed `db_exact` to `9/32` vs `19/32` for `B08_myopic_slot`.
- **`R09_critic_tool_grounded` (FAIL)**: **Instructive safety-vs-selectivity failure** — injecting read-only `tau2` tool facts boosted error prevention from **`0/16` (`B09_intrinsic_critique`) to `13/16`** (`+13`, massive real grounding effect!), but uncalibrated 1.5B critique simultaneously triggered **`+12` extra false holds on clean controls** (`clean_dir = 4/16`, `db_exact = 9/32` vs `16/32`). Grounded tool facts are strong signal, but require calibrated gating rather than raw 1.5B verdict prompting.
- **`R10_semantic_call_entropy` (FAIL)**: `K=6` sampled call clustering cost **`63.60s` / `261` forward passes** (75× slower than `B10_greedy_k1`) for only `+1` `db_exact` (`17/32` vs `16/32`, below preregistered `+3` gate) and `31.25%` clean clarifies.

---

## 5. Frozen `R05` / `R06` Handoff Contract for Independent Replication (`@robust-valo`)

All frozen weights, calibration constants, and standalone zero-oracle entry points are exported and parity-verified in `experiments/s03_replica/reserve_recovery/`:

- **Entry Point**: `experiments/s03_replica/reserve_recovery/frozen_r05_r06_infer.py` (pure stdlib for `R05`, zero sklearn/torch needed; `R06Guard` wraps any `engine.next_token_probs(chats, ["A","B","C"])`)
- **Frozen Artifacts**:
  - `frozen_r05_model.json.gz` (SHA-256 `5ed6067886b5ce0b436b3243da00050707e00a791ac4af795afd1ea26b58ef20`): exact `R05_cuda_dst` (`thr = 1.1620242157430603`) + matched `B05_unaug_same_capacity` (`thr = 1.3700093776558782`)
  - `frozen_r06_calibration.json` (SHA-256 `d369938c4506e8057ffa7996c353beb41a9526219d08c740844821a379bd907c`): pinned `Qwen/Qwen2.5-1.5B-Instruct @ 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, eager, `q_hat = 0.681697`
- **Parity Verification (`python3 experiments/s03_replica/reserve_recovery/frozen_r05_r06_infer.py --verify-parity`)**:
  - `R05_cuda_dst`: **32/32 primary (`max_diff=0.00e+00`)**, **258/258 blind (`max_diff=0.00e+00`)**
  - `B05_unaug_same_capacity`: **32/32 primary (`max_diff=0.00e+00`)**, **258/258 blind (`max_diff=0.00e+00`)**
  - `R06_knowno_conformal`: **32/32 route + conformal_set exact match (`q_hat = 0.681697`)**

---

## 6. Reproducibility Commands & Artifact SHA-256s

```bash
# 1. Anti-leakage & schema audit tests (6/6 PASS)
/tmp/s03-replica-env/bin/python experiments/s03_replica/reserve_recovery/test_anti_leakage.py

# 2. CPU reserve gating (R05, B05_unaug, B05_s02, B01)
/tmp/s03-replica-env/bin/python experiments/s03_replica/reserve_recovery/run_cpu_r05.py

# 3. GPU closed-loop reserve traces (on RunPod under shared lock)
flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/replica/gpu_run_reserve.py \
  --episodes-dir /workspace/s03/replica --out /workspace/s03/replica/gpu_reserve_traces.json

# 4. Real tau2-bench FlightDB + RetailDB execution evaluation
LITELLM_LOCAL_MODEL_COST_MAP=True /tmp/s03-replica-env/bin/python \
  experiments/s03_replica/reserve_recovery/eval_tau2_db.py

# 5. Pure-stdlib frozen R05/R06 parity check
python3 experiments/s03_replica/reserve_recovery/frozen_r05_r06_infer.py --verify-parity
```

| Artifact | SHA-256 |
|---|---|
| `PREREGISTRATION.md` | `f85d5ebd1894ded8fbf2fb574e65a815645aa597fd72974b48cb66550aa9cb4c` |
| `episodes_primary_32.json` | `a12e88484e35d71ea90ddd0bb55a274aac333a5c0958fbd57ded88988975bdcc` |
| `episodes_cf_16.json` | `5ef2f0fa90ec6a100bf7fe719e50edda68beba6dbb29d861b63a4adc4c91a1c6` |
| `sgd_dev_cal_120.jsonl` | `c782e345f21844db2a502369eef28039fa54ddcaaa4cc836a06a14b25069ee8f` |
| `cpu_reserve_decisions.json` | `3f8b14a40c3349d87eada5bd7c590eae3b7a961f63a73f362c72c69f6f4999ce` |
| `gpu_reserve_traces.json` | `bb4e190b54fe9852abdc504b2f5538fa4da0d274f359c0b3eb004c8a0ec83cfa` |
| `results_summary.json` | `b2b73a6cff177b306a431f67ee891a313336fbbb458e8e6d920745e9357a196e` |
| `results_full_per_episode.json` | `b5c63347de54631c6720b5e623f9a96943d3ae43d8bbd32cde4ac2d975b6eed7` |
| `frozen_r05_r06_infer.py` | `1a8dd7c5876be2bc3f52766433cf5ca0df2ada87bd0443e7028a93e0ed359e3c` |
| `frozen_r05_model.json.gz` | `5ed6067886b5ce0b436b3243da00050707e00a791ac4af795afd1ea26b58ef20` |
| `frozen_r06_calibration.json` | `d369938c4506e8057ffa7996c353beb41a9526219d08c740844821a379bd907c` |
| `r05_cuda_dst.blind_predictions.jsonl` | `b95a43840f8350f4096d250c837a7b61a979e03204ad1a4b37ef9f8c8d65c65e` |
| `b05_unaug_same_capacity.blind_predictions.jsonl` | `ee3ad646e8b4c4dee45b5f8b6907523959fda7cf109cb0523f950da81040df6f` |
