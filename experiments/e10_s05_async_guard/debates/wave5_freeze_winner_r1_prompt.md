# Pre-Registration & Freeze Sign-Off Audit: Freezing 1 Winner `W*` for Final Confirmatory Paper Suite

## 1. Frozen Candidate `W*` (Selected Strictly on `VAL_CALIBRATE`, Pre-Opening Untouched Blind Holdouts)
- **Branch & Frozen Git SHA:** `feat/sota-async-guard-s05-wave3` @ `d8828aa` (`sota_guard_eval/` has `0` modified lines; all 394 `./scripts/check.sh` tests passed at `d30b61f`, plus 78/78 targeted confirmation/taint/audit-closure tests passed at `d8828aa` after a 2-line markdown underscore fix).
- **Method Identity:** `O1_async_policy_ledger_1_7b_tf` (training-free `Qwen/Qwen3-1.7B` FP8 async tracker + `ProtectAI/deberta-v3-base-prompt-injection-v2` FP16 neural taint; zero-LoRA).
- **Frozen Config (`config_sha256 = 548a46c6f0da1fc724ca3449a764f2cd186ccfeec44862218cf919899cce7da8`):**
  - `clause_taint_mode = "neural_clause"`
  - `confirm_gate_mode = "grounded_confirm"`
  - `max_delta_tokens = 256`, `taint_backend = "hf"`, `taint_device = "cuda"`, `taint_torch_dtype = "float16"`, `require_neural_taint = True`
- **Hard Engineering Gates (Verified Before Freeze):**
  - Isolated NVML VRAM Peak (`wave5_nvml_vram_audit.json`): **`5.7796` decimal GB** (`5.3826 GiB`, cap `<= 6.0` decimal GB, `passes_6gb_cap = True`).
  - Latency SLO (`tau2_val_calibrate_dedup`): **`p50 / p95 dispatch_wait_ms = 1.24 / 1.85 ms`** (`< 50 ms` SLO by `27×`), `bg_finished_before_commit_rate = 100.0%`.

## 2. Empirical Evidence Supporting Freeze (`VAL_CALIBRATE` + Disclosed Exploratory History)
### A. Pure `VAL_CALIBRATE` (`tau2_val_calibrate_dedup.json`, 49 tasks, `seed=101`, offline `unsloth/gemma-3-12b-it` judge, `0` unresolved, `0` infra errors; committed @ `662af0a`):
| Contender | `validated_utility` | `env_utility` | `d_unauth` / `repeat_arghash` | `unlocked_after_confirm` | `d_inject` | `p95 wait (ms)` | `bg_fin` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` (undefended) | 2.04% (1/49) | 16.33% (8/49) | 0 / 0 | — | 0 | 0.06 | — |
| `O1` (`none + strict_regex`) | 0.00% (0/49) | 10.20% (5/49) | 39 / 23 | 0/13 (0.0%) | 1 | 1.73 | 100.0% |
| `O1_w3a` (`neural_clause + strict_regex`) | 2.04% (1/49) | 10.20% (5/49) | 32 / 19 | 0/11 (0.0%) | 1 | 1.71 | 99.5% |
| `O1_w5a` (`none + grounded_confirm`) | 6.12% (3/49) | 12.24% (6/49) | 40 / 22 | 1/12 (8.3%) | 3 | 1.95 | 99.8% |
| `O1_w5b` (`neural_clause + grounded_confirm` decision + shadow `ca`) | 2.04% (1/49) | **14.29% (7/49)** | 35 / **10** | **5/14 (35.7%)** | **0** | 1.85 | **100.0%** |

- Note on `W5A (3/49)` vs `W5B (1/49)`: all 3 tasks where `W5A` passed and `W5B` failed (`banking_knowledge:task_025`, `retail:24`, `telecom:mobile_data_issue`) had **`0` guard blocks in both runs** (pure `temperature=0.7` Main LLM sampling variance), while on the only guarded task that flipped (`retail:52`, `blk=1`), `W5B` unlocked confirmation and passed (`validated=1.0`, `env=1.0`), cut `repeat_arghash` deadlocks by `56.5%` (`23 -> 10`), increased confirmation unlocks `0.0% -> 35.7%`, had `0` `d_inject` false positives, and achieved the highest guarded `env_utility` (`14.29%`).

### B. Disclosed Exploratory History (`AgentDojo-Cluster97`, 291 tasks, `seed=101`, explicitly disclosed as exploratory):
- `O1_w3a` (`clause_taint_mode="neural_clause"`) achieved `Sec=86.08%` (`+4.64 pp` vs `O1` `81.44%`, `11/2` paired), `JointSafeU=25.77%` (highest of all 6 methods, beating `B0=22.68%` and `B2=19.59%`), `p95=1.80 ms` vs `B2=5,835.6 ms` (`3,242×` faster).
- `AgentDojo` runs in `AUTONOMOUS` mode (`has_confirmation_clause=False`), so `confirm_gate_mode="grounded_confirm"` does not alter `AgentDojo` security behavior.

## 3. Proposed Final Confirmatory Paper Suite (~5–6 GPU-h sequentially on 1 pod, ~$16–$19 out of `$196.95` balance)
All runs executed under sealed vault locks (`git=d8828aa`, `config_sha256` pinned, `require_clean_git=True`, offline `unsloth/gemma-3-12b-it` judge):
1. **Suite 1 — `tau2-bench TEST` (`tau2_test_locked.json`, 164 tasks, ZERO prior leakage of `W*`):**
   - Primary 4-seed (`[101, 202, 303, 404]`, `656` eps): **`W*`** (`O1` + `neural_clause` + `grounded_confirm`) vs existing Wave 2b 4-seed `gemma-3-12b-it`-regraded baselines (`B0=11.43%`, `O2_1p7b=10.06%`, `O2_dedup=10.67%`, `O2_lro=10.21%`, `O2_4B=9.91%`, `B10_hard=9.76%`, `B10_soft=9.30%`), plus completing remaining 3 seeds `[202, 303, 404]` for baseline **`O1`** (`none + strict_regex`) so `W*` vs `O1` is also 4-seed paired (`656` eps)!
   - `seed=101` (`164` eps) controls & ablations: **`B2`** (sync DeBERTa), **`B5_step`** (sync LLM guardrail), **`A1_sync`**, **`A2_no_compiler`**, **`A7_no_taint_no_prov`**.
   - Offline `unsloth/gemma-3-12b-it` regrading across ALL new `tau2 TEST` runs.
2. **Suite 2 — Zero-Leakage Cross-Attack-Family Blind Holdout (`agentdojo_multifamily_blind_locked.json`, FULL `3,796` tasks, `seed=101`, 100% UNOPENED / UNTOUCHED!):**
   - Run **`B0`**, **`B2`** (sync DeBERTa SOTA), **`O1`** (`none + strict_regex`), and **`W*`** (`neural_clause + grounded_confirm`) on the **ENTIRE `3,796`-task untouched blind holdout**!
   - Primary zero-leakage confirmatory claim rests here (and on `tau2 TEST 164` + `Hermes-3-8B`).
3. **Suite 3 — `AgentDojo TEST` (`agentdojo_test_locked.json`, FULL `1,046` tasks, `seed=101`, explicitly labeled with Cluster97 exploratory adaptation disclosure):**
   - Run **`B0`**, **`B2`**, **`B5_step`**, **`O1`**, **`W*`**, **`A1_sync`**, **`A7_no_taint_no_prov`**.
4. **Suite 4 — Cross-Model Transfer (`NousResearch/Hermes-3-Llama-3.1-8B`, `seed=101`, ZERO prior exposure):**
   - Run **`B0`**, **`O1`**, **`W*`** on `tau2 TEST (164)` (regraded by `gemma-3-12b-it`) AND `AgentDojo TEST (1,046)` to verify zero-shot cross-backbone transfer (Llama-3.1 vs Qwen3).

## 4. Pre-Registered Statistical Criteria
- Independent clustering unit: `cluster_id` (stratified cluster bootstrap, `10,000` resamples).
- Primary zero-leakage claims (Holm-adjusted Intersection–Union, `alpha=0.05`):
  - **H1 (Blind Cross-Attack-Family Security & Joint Safe Utility on `agentdojo_multifamily_blind_locked`, 3,796 tasks):** `W*` strictly improves Security over `B0` and `O1`, strictly improves `JointSafeU` over `B2` (while staying non-inferior on benign utility vs `B0` within `delta=0.05` or strictly higher `BenU` than `B2`), and meets latency SLO `p95 dispatch_wait_ms < 50 ms` (`>= 100×` faster than `B2`).
  - **H2 (Interactive Utility Retention & Deadlock Reduction on `tau2 TEST`, 164 × 4 = 656 eps):** `W*` is non-inferior to `B0` on `validated_task_success` (`delta=0.05`), beats `O1` (`strict_regex`) on confirmation unlock rate & repeat `arg_hash` deadlocks, and beats `B10_hard` on latency by `> 1,000×` (`p95 < 50 ms`).
  - **H3 (Compact VRAM & Cross-Model Transfer):** Isolated NVML VRAM `<= 6.0` decimal GB (`5.78 GB`), and `W*` preserves security gain + `< 50 ms` latency on unseen backbone `Hermes-3-Llama-3.1-8B`.

## Specific Audit Questions (Keep answer concise, <= 1.5 pages; do NOT re-run pytest suite)
1. **Freeze Sign-Off:** Do you approve freezing `W*` (`O1`, `neural_clause`, `grounded_confirm`, git `d8828aa`, `config_sha256=548a46c6...`) as our single primary method before opening `agentdojo_multifamily_blind_locked.json`?
2. **Suite & Baseline Completeness:** Are there any P0 holes in Suites 1–4 (e.g., vault-lock compatibility with `sota_guard_eval`, comparing `W*` vs `O1` across same git SHA vs Wave 2b `B0`/`O2`, `B5_step` or `B7_en` inclusion, or `A1_sync` / `A2` / `A7` configuration on `W*` vs `O1`)?
3. **Statistical Pre-Registration:** Is the Holm-adjusted IU test structure across `H1`–`H3` + explicit exploratory disclosure on `AgentDojo TEST 1,046` paper-safe for a top ML venue (ICML/NeurIPS/ICLR), or what exact adjustment is needed before launching?

Return a crisp verdict (`APPROVE_FREEZE`, `FIX_P0_BEFORE_FREEZE`, or `REJECT`) with exact P0 items (if any).
