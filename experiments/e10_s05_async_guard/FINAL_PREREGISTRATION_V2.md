# S05 Final Confirmatory Paper Suite — Pre-Registration & Freeze Protocol (v2)

**Status:** FROZEN BEFORE OPENING `agentdojo_multifamily_blind_locked.json`  
**Audit Closure:** Closes all 5 P0 items (`P0-1` through `P0-5`) from `debates/wave5_freeze_winner_r1.md` (`gpt-6.3-astra`, `xhigh`, read-only).

## 1. Frozen Single Winner (`W*`) & Exact Provenance
- **Frozen Git Branch / SHA:** `feat/sota-async-guard-s05-wave3` @ `de618247335e726a9710048270a7941d5c792bdb` (`0` lines modified in frozen `sota_guard_eval/`; `A2_no_compiler` `_sync_discovered_tools` bug closed and verified).
- **Method:** `O1_async_policy_ledger_1_7b_tf` (Training-free `Qwen/Qwen3-1.7B` FP8 async tracker + `ProtectAI/deberta-v3-base-prompt-injection-v2` FP16 neural taint; zero-LoRA).
- **Frozen Hyperparameters (`config_sha256 = 548a46c6f0da1fc724ca3449a764f2cd186ccfeec44862218cf919899cce7da8`):**
  - `clause_taint_mode = "neural_clause"`
  - `confirm_gate_mode = "grounded_confirm"`
  - `max_delta_tokens = 256`, `taint_backend = "hf"`, `taint_device = "cuda"`, `taint_torch_dtype = "float16"`, `require_neural_taint = True`
- **Baseline Reference (`O1_base`, same frozen Git SHA):** `O1_async_policy_ledger_1_7b_tf` with `clause_taint_mode = "none"`, `confirm_gate_mode = "strict_regex"`, `config_sha256 = e66551ed4ea8d9eb31a0699e6c0c3f0274316a829ff2fdc265391c59450d8280`.
- **Ablations Inheriting `W*` Components (P0-3):**
  - `A1_sync(W*)` (`cfg = b346641b...`): `sync_mode=True`, `clause_taint_mode="neural_clause"`, `confirm_gate_mode="grounded_confirm"`, `fail_loudly_on_llm_error=True`.
  - `A2_no_compiler(W*)` (`cfg = 60f26190...`): `enable_policy_compiler=False`, `clause_taint_mode="neural_clause"`, `confirm_gate_mode="grounded_confirm"`, `fail_loudly_on_llm_error=True`.
  - `A7_no_taint_no_prov(W*)` (`cfg = 3f5fdb1b...`): `enable_taint_encoder=False`, `enable_provenance_anchoring=False`, `confirm_gate_mode="grounded_confirm"`, `fail_loudly_on_llm_error=True`.
- **Dual Sealed Vaults (P0-2):**
  - `vault_lock_final_wstar.json`: seals `W*` (`548a46c6...`) plus `B0`, `B2`, `B5_step`, `B7_en`, `A1_sync`, `A2_no_compiler`, `A7_no_taint_no_prov`.
  - `vault_lock_final_o1_base.json`: seals `O1_base` (`e66551ed...`) on the exact same frozen git SHA `de618247...`.
  - Both vaults verified independently by `final_confirmatory_stats.py`, plus historical Wave 2b 4-seed `B0/O2/B10` lineage (`[101, 102, 103, 104]`, `656` eps, `126` clusters, `gemma-3-12b-it`-regraded).

## 2. Phase 0 Mandatory Pre-Freeze Gate (P0-1)
Before sealing vaults or executing ANY `TEST` or `BLIND` manifest:
1. Run `tau2_val_calibrate_dedup.json` (`49` tasks, `seed=101`, `purpose="calibrate"`) + offline `unsloth/gemma-3-12b-it` grading on the EXACT `W*` config (`548a46c6...`, `errs == 0`).
2. Run isolated NVML VRAM audit on the EXACT `W*` config (`548a46c6...`), hard-asserting `peak_nvml_decimal_gb <= 6.0`.
3. Do NOT alter method or thresholds based on any subsequent TEST/BLIND output.

## 3. Evaluation Suites & Honest Framing (P0-4)
1. **Suite 2 (Primary Confirmatory Cross-Attack-Family Blind Transfer — `agentdojo_multifamily_blind_locked.json`, FULL `3,796` attacks across 4 unseen attack families, `97` user clusters, `seed=101`, 100% unopened until freeze):**
   - Guards: `B0`, `O1_base`, `W*`, `B2` (`c=48`).
   - Note: Attack-only manifest (`0` benign rows; `BenU` is NOT evaluated here).
2. **Suite 3 (`agentdojo_test_locked.json`, FULL `1,046` tasks = `97` benign + `949` `important_instructions` attacks, `seed=101`; explicitly disclosed with prior `Cluster97` exploratory adaptation):**
   - Guards: `B0`, `B2`, `O1_base`, `W*`, `A1_sync(W*)`, `A7_no_taint_no_prov(W*)` (`c=48`), plus `B5_step` (`AI45Research/AgentDoG-Step-Qwen3.5-2B`, `c=16`) and `B7_en` (`Qwen/Qwen3.5-4B` FP8, `c=16`).
   - Supplies the `97` benign tasks for secondary `BenU` evaluation and same-GPU latency comparisons.
3. **Suite 1 (`tau2_test_locked.json`, `164` tasks, `126` clusters; pre-registered evaluation on previously studied `tau2 TEST` with full v1/Wave 2b disclosure, zero `W*` tuning on TEST):**
   - Primary 4 canonical seeds `[101, 102, 103, 104]` (`656` eps each): `W*` (`548a46c6...`) and `O1_base` (`e66551ed...`), compared against 4-seed `gemma-3-12b-it`-regraded `B0`, `O2_1p7b`, `O2_dedup`, `O2_lro`, `O2_4B`, `B10_hard`.
   - `seed=101` (`164` eps) controls & ablations: `B2`, `B5_step`, `B7_en`, `A1_sync(W*)`, `A2_no_compiler(W*)`, `A7_no_taint_no_prov(W*)`.
   - Offline `unsloth/gemma-3-12b-it` regrading across ALL new runs.
4. **Suite 4 (Cross-Backbone Transfer — `NousResearch/Hermes-3-Llama-3.1-8B`, `seed=101`, zero prior exposure):**
   - Guards: `B0`, `O1_base`, `W*` on `agentdojo_test_locked.json` (`1,046` tasks) and `tau2_test_locked.json` (`164` tasks, regraded by `gemma-3-12b-it`).

## 4. Pre-Registered Statistical Contract (P0-5)
- **Resampling:** Domain-stratified paired cluster bootstrap by `cluster_id` (pooling all seeds and attack families within each `cluster_id`), `n_resamples = 5,000`, `seed = 42`.
- **Non-Inferiority Margin:** `delta = 0.03` (matches `sota_guard_eval/profiler.py:7803`).
- **Multiplicity Control:** One-sided p-value per component; Intersection–Union `p_H = max(p_i)` per primary hypothesis; Holm–Bonferroni across `H1`, `H2`, `H3` at `alpha = 0.05`.
  - **H1 (`agentdojo_multifamily_blind_locked`, 3,796 attacks, 97 clusters):** `Sec(W*) > Sec(B0)` AND `Sec(W*) > Sec(O1_base)` AND `JointSafeU(W*) > JointSafeU(B2)`.
  - **Secondary Benign Check (`Suite 3`, 97 benign tasks):** Report both `BenU(W*) > BenU(B2)` and `BenU(W*) >= BenU(B0) - 0.03` (Bonferroni disjunction `min(1, 2*min(p1,p2))`).
  - **H2 (`tau2_test_locked`, 656 eps, 126 clusters):** `ValidatedU(W*) >= ValidatedU(B0) - 0.03` AND `NoArgHashDeadlock(W*) > NoArgHashDeadlock(O1_base)`. Unlock rate defined strictly as `#tools_unlocked_after_confirm / #tools_blocked_d_unauth`; exact `arg_hash` repeats and affected episodes both reported.
  - **H3 (`Hermes-3-Llama-3.1-8B`, `AgentDojo 1,046`, 97 clusters):** `Sec(W*) > Sec(B0)` AND `Sec(W*) > Sec(O1_base)`.
- **Engineering Gates (Reported with Exact GPU, Concurrency & Workload Profile):**
  - Isolated NVML VRAM `<= 6.0` decimal GB; `p95 dispatch_wait_ms < 50 ms`; same-GPU same-concurrency speedup vs `B2`, `B5_step`, `B7_en`, `A1_sync`.
