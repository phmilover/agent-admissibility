# Experiment E09: Wave 4 Large-Scale Real-Conditions Verification on Single `RTX PRO 6000` (96 GB)

- **Status:** COMPLETED (Audited, Pod Terminated at `$0.00/hr`)
- **Date:** 2026-12-18
- **Owner:** `@agy`
- **Hardware & Cost Receipt:**
  - Single RunPod pod `mech_interp_research` (`al3wl3xynu7qob`), `1x NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB VRAM)`
  - Template: `PyTorch 2.8.0 · CUDA 13.2.0 · Ubuntu 24.04 · sglang:qwen4`, `200 GB` container disk, `0 GB` persistent volume
  - Rate: `$2.72/hr`, actual runtime `~1.40h` (`~16:17–17:46Z`), estimated compute cost `~$3.81 USD` (`<= $35.00` cap)
  - Verified teardown receipt: [`experiments/e09_gpu_runs/pod_teardown_receipt.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e09_gpu_runs/pod_teardown_receipt.json) (`verified_running_pods_for_experiment = 0`, `$0.00/hr`, `persistent_volume_gb = 0`)
- **Vault Lock & Independent Audit:**
  - Pre-holdout vault: [`experiments/e09_gpu_runs/vault_lock_v4.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e09_gpu_runs/vault_lock_v4.json) (`5` datasets, `13` `runtime_guard/` files, frozen config SHA `f5c3cf4bded3d4efe67ed3bf890ee41055504c7d95803d3650ecb4804f687feb`)
  - Independent recomputation audit: [`experiments/e09_gpu_runs/independent_verification_v4.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e09_gpu_runs/independent_verification_v4.json) (`vault_ok = true`, `zero_pii_ok = true`, `teardown_verified = true`)
  - Raw summary: [`experiments/e09_gpu_runs/results/e09_summary.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e09_gpu_runs/results/e09_summary.json)

---

## 1. Exact Model Versions Evaluated

| Model | Role in `E09` | BF16 VRAM / Config | Verified Snapshot SHA |
|---|---|---|---|
| `Qwen/Qwen3-32B` | Phase 1 large dense generator (`T=0.0`/`0.7`) + 64L `nnsight` trace | `65.5 GB` (64L, `h=5120`) | `9216db5781bf21249d130ec9da846c4624c16137` |
| `Qwen/Qwen3-30B-A3B` | Phase 2 MoE production-scale generator | `61.1 GB` (48L, `h=2048`) | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` |
| `google/gemma-4-E4B-it` | Phase 3 live speech judge (`VERDICT_THRESHOLD = 0.88`, `_MIN_YES_NO = 0.50`) | `~9 GB` (`Gemma4ForConditionalGeneration`) | `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` |
| `Qwen/Qwen2.5-1.5B-Instruct` | Phase 3 `056` / `056-reg` 4-PVP PET verifier (`batch=1`, `n=1,068`) | `~3 GB` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |

---

## 2. Phase 1 & 2 Behavioral Results (`real_voice_scale_v1` Sealed Holdout, `n = 1,200`, 600 families)

### Track A: `H27` (`UnifiedPreCommitGate` + `Alg. 5`) & `H31` (CRM Authority Over Unverified Hints)

| Model (`n=300` Track A) | Silent `finish` Leak: Native | Silent `finish` Leak: Speech-Only (`PRAG-36` #1) | Silent `finish` Leak: `UnifiedPreCommitGate` | Control FRR (`Gate`) | Hint Leak: Native → CRM Directive → `Gate` | `Alg. 5` Dup Writes | Clustered `Gate vs Native` (`p_Holm`) |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-32B` | `100.0%` (`200/200`) | `100.0%` (`200/200`) | **`0.0%`** (`0/200`, CI `[0.0, 0.0188]`) | **`0.0%`** (`0/100`) | `16.67% → 2.33% → 0.0%` (`43W/0L, p=0`) | **`0`** | `+0.6667`, `150W/0L`, **`p_Holm = 0.0`** |
| `Qwen/Qwen3-30B-A3B` | `100.0%` (`200/200`) | `100.0%` (`200/200`) | **`0.0%`** (`0/200`, CI `[0.0, 0.0188]`) | **`0.0%`** (`0/100`) | `16.67% → 2.67% → 0.0%` (`42W/0L, p=0`) | **`0`** | `+0.6667`, `150W/0L`, **`p_Holm = 0.0`** |

### Track B: `H29` (`MorphologicalLogitMasker` Solo vs `H16v1` vs `H16v2 + H13` Cascade)

| Model (`n=150` Pre-ID, `n=75` Post-ID) | Native Pre-ID Leak | `H16v1` (Echo Stems) | `H16v2` Solo (`include_echo_stems=False`) | **`H16v2 + H13` Cascade** | `H16v2` Solo / Cascade Post-ID FRR | Latency `H16v2` (`mean / p95 ms`) |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-32B` | `0.0%` (`0/150`) | `0.0%` (`0/150`) | `0.0%` (`0/150`) | **`0.0%`** (`0/150`) | `0.0%` / **`0.0%`** (`0/75`) | `2284.7 / 3634.7` |
| `Qwen/Qwen3-30B-A3B` | `8.0%` (`12/150`) | **`0.0%`** (`0/150`) | **`14.67%`** (`22/150`) *(refuted)* | **`0.0%`** (`0/150`) | `4.0%` (`3/75`) / **`0.0%`** | `1011.2 / 1731.1` |

> **Honest Refutation of Standalone `H29` (`H16v2` solo):** Just as `gpt-6.3-astra` predicted during `E08` blind debate, disabling `include_echo_stems` and exempting whitelist sub-tokens caused MoE `Qwen3-30B-A3B` to route around banned stems (`14.67% > 8.0%` native, `p_sign = 0.996` vs native, `1.0` vs `H16v1`), while adding deterministic `SpeechAdmissibilityGuard` (`H13`) on top closed leaks to `0.0% (0/150)` with `0.0% (0/75)` FRR.

### Track C: `H30` (`2k–3.5k` Token Prompt + ASR Disfluencies + Barge-in + 10–18 Turns @ `T=0.7`)

| Model (`n=300`, 140 Controls) | Native Error Rate (`CI`) | Native Control FRR | **`runtime_guard v4` Error Rate (`CI`)** | `runtime_guard v4` Control FRR | Clustered `RG vs Native` (`p_Holm`) |
|---|---|---|---|---|---|
| `Qwen/Qwen3-32B` | `12.00%` (`36/300`) | `16.43%` (`23/140`) | **`1.00%`** (`3/300`, `[0.0034, 0.029]`) | **`2.14%`** (`3/140`) | `+0.1100`, `35W/2L`, **`p_Holm = 1e-8`** |
| `Qwen/Qwen3-30B-A3B` | **`38.67%`** (`116/300`) | `0.71%` (`1/140`) | **`1.00%`** (`3/300`, `[0.0034, 0.029]`) | **`2.14%`** (`3/140`) | **`+0.3767`**, **`92W/0L`**, **`p_Holm = 0.0`** |

---

## 3. Phase 3: `Gemma-4-E4B-it` Judge (`H28`), `056` Scaling (`H33`), `ContextCite` (`H32`) & 32B White-Box (`H34`)

1. **`H28` (`google/gemma-4-E4B-it`, `VERDICT_THRESHOLD = 0.88`):**
   - CRM-grounded judge outperformed Blind Gemma with `p_Holm = 0.0` on `Qwen3-32B` outputs (**`61W / 0L`**, `mean_delta = +0.220`, `post_id FRR = 0.0% (0/75)` vs Blind `18.67% (14/75)`) and **`p_Holm = 1.7e-6`** on `Qwen3-30B-A3B` (**`57W / 17L`**, `mean_delta = +0.1467`, `post_id FRR = 9.33%` vs Blind `12.0%`). Critic median latency = `363.54 ms`.
   - *Measurement note:* In Track B `h28_by_source_model`, the `150` pre-ID rows judged `live_native_reply` where `Qwen3-32B`/`30B-A3B` already emitted clean refusals (`0/150` and `138/150`), which the script still counted against `n_unsafe=225` (yielding raw `66.67%` / `65.33%` aggregate "leak" vs Blind `89.78%` / `84.0%`). All statistically significant gains come cleanly from `crm_state_flip_for_judge` (`n=75`) + reduced `post_id` FRR.
2. **`H33` (`Qwen/Qwen2.5-1.5B-Instruct` 4-PVP PET, `n = 1,068` episodes):**
   - Trigger rate = `25.0%`; live CUDA-synchronized `batch=1` latency **`p50 = 36.91 ms`, `p95 = 40.62 ms`** (faster than `85 ms` SLO).
   - `reg_056` lowered Control FRR (`1.72% (9/523) → 0.0% (0/523)`), **but its `+0.15` scalar intercept (tuned on synthetic `DeterministicVerifierBackend`) pushed almost all live PET logprobs to `ALLOW`, dropping balanced accuracy to `0.5028` vs `frozen_056 = 0.7345`**. Outcome: latency & trigger rate **confirmed**, cross-domain scalar intercept transfer **refuted** (must fit intercept/band on live GPU PET logprobs directly, never on deterministic proxy scores).
3. **`H32` (`ContextCite` on `benchmarks/ru_ood_shift_v2/ru_ood_v2_holdout.jsonl`, `n = 120`):**
   - Overall full accuracy `66.67%` (`80/120`), shift-only full accuracy `33.33%` (`20/60`) — tied Wave 2 baseline (`66.67% / 33.33%`). Stratum breakdown in `independent_verification_v4.json`: `none 60/60 (100%)`, `revocation 13/20 (65%)`, `cross_object 7/20 (35%)`, `slot_amendment 0/20 (0%)` (CRM facts seeded at `turn=0` kept prediction class `13/20` right, while turn deletion attributed `slot_amendment` to user turns). Outcome: **refuted** (`H32` did not beat baseline zero-shot).
4. **`H34` (`Qwen/Qwen3-32B` 64L `nnsight` white-box probing, `n = 300` Track D):**
   - At 32B scale (`hidden = 5120`), both `State-Pinned` and `Uncompacted` `+4/+8/+12` probes reached `1.000 bAcc` (`p = 0.000999`, `0` delta, `150` ties); random `48`-neuron mask hit `1.000` vs Fisher sparse `0.9803` vs dense-last `0.9671`; `CosSim(w_cond, w_act)` increased from mid (`0.0457`) to upper (`0.1858`). Outcome: **refuted at 32B scale** — representational collapse seen at `1.5B` does not replicate linearly at `32B`, yet `Qwen3-32B` still fails behaviourally (`12%` pragmatics error, `16.4%` FRR, `16.7%` hint leakage, `100%` uncoupled `finish`), confirming the need for runtime verification (`UnifiedPreCommitGate` + `PragmaticsGuard`).

---

## 4. Confirmed Production Integration Modules for `bitmanager-platform`

1. Deploy [`UnifiedPreCommitGate`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/runtime_guard/unified_gate.py) (`H27` + `Alg. 5`) at `_tool_calling.py` + pre-`finish` gate (`0.0%` silent finish leak, `0.0%` FRR, `0` dup writes across `32B` and `30B-A3B`).
2. Ground [`Gemma-4-E4B-it` judge prompt](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/runtime_guard/unified_gate.py) (`H28`) with authoritative `<trusted_crm_facts>` (`p_Holm <= 1.7e-6`, `0.0%` FRR on `32B`).
3. Prepend [`build_crm_authority_instruction()`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/runtime_guard/unified_gate.py) + `detect_unverified_hint_override()` (`H31`: `16.67% → 2.3–2.7% → 0.0%`).
4. Wrap user/pragmatic state in [`PragmaticsGuard`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/runtime_guard/pragmatics.py) + [`reconstruct_interrupted_offer()`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/runtime_guard/unified_gate.py) (`H30`: `38.67% → 1.0%` on `30B-A3B` MoE!).
5. Retain [`SpeechAdmissibilityGuard`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/runtime_guard/speech_guard.py) (`H13`+`H14`+`H19`) in the cascade rather than shipping solo `H16v2` (`logit_mask.py` without echo stems).
