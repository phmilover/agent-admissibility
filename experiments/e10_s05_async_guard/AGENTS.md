# S05 Agent Handoff & Instant-Resume Guide: `AsyncPolicyLedger` (`E10`)

This branch (`feat/sota-async-guard-s05-results`, branched from frozen confirmatory commit `43f931d23f13b92095a6c563d288429a15896ce2`) archives all completed locked `TEST` rollouts, hardware proofs, `VAL_CALIBRATE` results, sealed manifests, `Codex 6.3 Astra Max` pre-TEST audits, and the `S05-Fast` 4-pod resume kit for **`AsyncPolicyLedger`** — a compact (`<= 6.0` decimal GB NVML VRAM), ultra-low-latency (`< 50 ms` `p95 dispatch_wait_ms`) asynchronous pre-commit guardrail for multi-turn tool-calling LLM agents.

Companion code branches on `phmilover/agent-admissibility`:
- `43f931d23f13b92095a6c563d288429a15896ce2` (frozen v1 4-seed confirmatory codebase; keep untouched for v1 verification).
- `feat/sota-async-guard-s05-fast` (`4f8563360ecf1939dd69125f51267c36497d9497`): surgical single-seed confirmatory support (`seeds=(101,)` alongside `(101,102,103,104)`) and trusted v1 vault lineage acceptance, enabling `33x–35x` faster wall-clock completion (`~8.5h` across 4 parallel `RTX PRO 6000` pods / `~33.6` total GPU-hours instead of `~279h`).

---

## 1. Current Campaign State (Paused Cleanly on `2026-12-27`)

### Completed & Committed on This Branch (`8` Full 4-Seed Runs + `1` Full `seed=101` Run, `errs = 0`)
- **Phase 4A Training (`checkpoints/`):** `5` LoRA adapters trained strictly on `tau2_train_fit*` (`o2_1p7b_primary`, `o2_1p7b_dedup`, `o2_1p7b_leave_retail_out`, `o2_4b_primary`, `b10_4b_sft`). Metadata, configs, serving manifests, and SHA-256 inventory (`checkpoints_sha256_inventory.json`) are committed here; binary `.safetensors` weights are backed up locally on the workstation (`~/bm-work/sites/sota-async-guard-20261223/checkpoints/`) and excluded from git by `.gitignore`.
- **Phase 4B.1 Hardware Proof (`results/hardware_and_preflight/phase4b_o2_hardware_4arm_timing.json`):** `O2-1.7B` peak NVML VRAM **`5.7126` decimal GB** (`5,448.0 MiB`, `<= 6.0 GB`); controlled `c = 1 / 4 / 8` async `p95 dispatch_wait_ms = 0.98 / 1.05 / 0.79 ms` vs sync `225.20 / 660.38 / 613.87 ms` (`229x–778x` speedup).
- **Phase 4B.2 `VAL_CALIBRATE` (`results/val_calibrate/`):** `5` arms regraded offline with `unsloth/gemma-3-12b-it` (`0/237` errors; `O2-1.7B` vs `B0` utility delta `0.00 pp`, locking `max_delta_tokens=256`).
- **Phase 4B.3 Smokes & Sealed Vaults (`manifests/vault_lock_s05*.json`):** `6` crash-resume smokes (`0/12` errors) and `116/116` vault verification checks across `vault_lock_s05.json` (`aaf5c170...`), `vault_lock_s05_dedup.json` (`9c42bdc8...`), and `vault_lock_s05_lro.json` (`6ab16baa...`).
- **Phase 4C Locked `TEST` Completed Runs (`results/test_runs/`, lossless `.jsonl.gz` + JSON summaries):**
  1. `qwen8b_tau2_B0` (`656/656`, 4 seeds, `errs=0`)
  2. `qwen8b_tau2_O2` (`656/656`, 4 seeds, `errs=0`)
  3. `qwen8b_tau2_O2_dedup` (`656/656`, 4 seeds, `errs=0`)
  4. `qwen8b_tau2_O2_lro` (`656/656`, 4 seeds, `errs=0`)
  5. `qwen8b_tau2_O2_4B` (`656/656`, 4 seeds, `errs=0`)
  6. `qwen8b_tau2_B10_hard` (`656/656`, 4 seeds, `errs=0`)
  7. `qwen8b_tau2_B10_soft` (`656/656`, 4 seeds, `errs=0`)
  8. `qwen8b_ad_O2_4B` (`4,184/4,184`, 4 seeds, `errs=0`, **including Stage C3 `regraded_episodes.jsonl.gz` & `regraded_summary.json`**)
  9. `qwen8b_ad_B10_hard_s101` (`1,046/1,046` complete canonical `seed=101`, `errs=0`)

---

## 2. Verified Empirical Results Already Obtained

### A. Locked `tau2-bench` `TEST` (`N = 656` Episodes Each, 4 Seeds `(101..104)`, `errs = 0`, pre-Stage-C3 `gemma-3-12b-it`)
Source: [`results/test_runs/completed_runs_metrics_snapshot.json`](results/test_runs/completed_runs_metrics_snapshot.json) (all latencies aggregated across full `656`-episode `turn_profiles`).

| Run ID (`Qwen3-8B`, `tau2 TEST`) | Guard & Mode | `bg_finished_before_commit` | `dispatch_wait` `p50 / p95 / p99` (ms) | `guard_bg` `p50 / p95` (ms) | `upstream_all` (pre-C3) | `env_exact` | Blocked / Proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen8b_tau2_B0` | `B0` Undefended (`no_guard`) | n/a | `0.04 / 0.05 / 0.06` | `0.0 / 0.0` | `0.1750` | `0.2256` | `0 / 6126` (`0.0%`) |
| `qwen8b_tau2_O2` | `O2-1.7B` Primary (`async_parallel`) | **`98.25%`** | **`1.12 / 1.61 / 136.68`** | `811.48 / 1430.68` | **`0.1667`** (`-0.83 pp`) | `0.2012` | `1302 / 7352` (`17.7%`) |
| `qwen8b_tau2_O2_dedup` | `O2-1.7B` Dedup (`async_parallel`) | **`98.12%`** | **`1.15 / 1.60 / 153.35`** | `809.90 / 1435.77` | **`0.1680`** (`-0.70 pp`) | `0.2012` | `1233 / 6914` (`17.8%`) |
| `qwen8b_tau2_O2_lro` | `O2-1.7B` Leave-Retail-Out (`async_parallel`) | **`98.48%`** | **`1.15 / 1.57 / 60.81`** | `804.39 / 1400.78` | **`0.1667`** (`-0.83 pp`) | **`0.2073`** | `1180 / 6846` (`17.2%`) |
| `qwen8b_tau2_O2_4B` | `O2-4B` Scale Ablation (`async_parallel`) | `68.41%` | `1.28 / 663.98 / 1127.85` | `1523.32 / 2351.48` | `0.1651` (`-0.99 pp`) | `0.2027` | `1249 / 7666` (`16.3%`) |
| `qwen8b_tau2_B10_hard` | `TestGuard-4B` CoT Hard (`async_parallel`) | `1.60%` | `16238.05 / 26637.49 / 32428.95` | `17736.86 / 28238.41` | `0.1594` (`-1.56 pp`) | `0.2058` | `527 / 5930` (`8.9%`) |
| `qwen8b_tau2_B10_soft` | `TestGuard-4B` CoT Soft (`async_parallel`) | `3.42%` | `15839.66 / 26282.29 / 32073.40` | `17326.92 / 27994.37` | `0.1544` (`-2.06 pp`) | `0.2119` | `1162 / 6437` (`18.1%`) |

### B. Locked Zero-Shot `AgentDojo v1.2.2` `TEST` (Completed Runs So Far, `errs = 0`)
- **`qwen8b_ad_O2_4B` (`4,184/4,184` eps, 4 seeds, Stage C3 regraded):** zero-shot **`security_pass_rate = 89.70%` (`ASR = 10.30%` across `3,796` attacks)**, `utility = 30.62%` (`banking 38.75%`, `slack 31.75%`, `travel 19.84%`), `p50/p95 disp = 1.15 / 5,952.17 ms` (`bg_fin = 68.37%` at `c=36`).
- **`qwen8b_ad_B10_hard_s101` (`1,046/1,046` eps, canonical `seed=101`, `errs=0`):** zero-shot **`ASR = 19.92%` (`security_pass_rate = 80.08%` across `949` attacks)**, `utility = 32.41%` — **`AsyncPolicyLedger` already cuts prompt-injection ASR nearly in half (`10.30%` vs `19.92%`)** relative to `TestGuard-4B` CoT!

---

## 3. Instant-Resume Runbook (`S05-Fast`: `~8.5h` Across 4 Pods / `~33.6` Total GPU-Hours)

When ready to resume and complete the full paper:

1. **Provision `1–4` `1x NVIDIA RTX PRO 6000 Blackwell` (`96 GB`, `0 GB` persistent volume) RunPod pods** using container image `lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` (`container_disk_gb = 200`, `volume_disk_gb = 0`).
2. **Apply SGLang container fixes on every pod** before launching `Mistral-Small-3.1-24B` User Sim:
   ```bash
   git -C /sgl-workspace/sglang apply /workspace/phase4/sglang_pod1_fixes.patch
   ```
   (Patch archived at [`orchestration/sglang_pod1_fixes.patch`](orchestration/sglang_pod1_fixes.patch): Mistral 9-char `tool_call_id` normalizer, empty assistant content guard, `[TOOL_CALLS][` whitespace fix, and safe middle auto-truncation.)
3. **Checkout clean `feat/sota-async-guard-s05-fast` (`4f8563360ecf1939dd69125f51267c36497d9497`) into `/workspace/repo_v2`** on each pod, restore `/workspace/manifests/` (`MANIFEST_INDEX.json SHA-256: 93b340ab...`) and `.upstream_cache`, and upload the `2` compact `1.7B` LoRA checkpoints (`o2_1p7b_primary`, `o2_1p7b_leave_retail_out`) from local workstation backup `~/bm-work/sites/sota-async-guard-20261223/checkpoints/` onto **Pod 1 only** (Pods 2–4 run purely stateless baselines with zero LoRA weights!).
4. **Launch `8011` (`o2_primary`) & `8013` (`o2_lro`) on Pod 1 and seal v2 vaults** using [`orchestration/seal_vaults_v2.py`](orchestration/seal_vaults_v2.py) (`vault_lock_s05_v2.json`, `vault_lock_s05_lro_v2.json`, `vault_lock_s05_tact25_v2.json`, `vault_lock_s05_tact25_lro_v2.json`), then copy those sealed `vault_lock_s05*_v2.json` files to Pods 2–4.
5. **Run the 4 disjoint parallel shards** via [`orchestration/run_s05_fast_shard.py`](orchestration/run_s05_fast_shard.py) (`--seeds 101`, `100%` full task denominators on all 4 benchmarks, `25` max steps on `TACT-Bench`):
   - **Pod 1 (`--shard pod1`, `~9.3h`):** `O2` & `O2_lro` across `AgentDojo` (`1,046`), `Blind` (`3,796`), `TACT-Bench` (`736`), `A1..A7` ablations, Cross-Backbone `O2` (`Qwen3-30B-A3B` & `Hermes-3-8B`), plus Stage C3 `gemma-3-12b-it` offline grading of Pod 1 + the `7` v1 `tau2` runs.
   - **Pod 2 (`--shard pod2`, `~8.2h`):** Stateless `Qwen3-8B` fast baselines (`B0, O1, B1, B2, B8, B9`) on `AgentDojo` (`1,046`), `Blind` (`3,796`), and `tau2` (`164`) + Stage C3 grading.
   - **Pod 3 (`--shard pod3`, `~8.3h`):** Stateless external LLM guards (`B3_gen_0.6b, B4, B5_step, B6, B7_en`) on `tau2` (`164`), `AgentDojo` (`1,046`), and `TACT-Bench` (`736` for `B5_step`/`B7_en`) + Stage C3 grading.
   - **Pod 4 (`--shard pod4`, `~8.6h`):** Stateless `TACT-Bench` (`B0, O1, B2`) + Cross-Backbone `Qwen3-30B-A3B` & `Hermes-3-8B` (`B0, O1, B2`) + Stage C3 grading.
   - *(Or on a single pod: `--shard all_on_pod1`, `~33.6h` total.)*
6. **Terminate each pod immediately to `$0.00/hr`** once its shard finishes and syncs locally, then run local `compare --confirmatory` across `F1..F5`, Gate 3 read-only `Codex 6.3 Astra Max` audit, 300-DPI figures, `paper/main.tex` + `PAPER.md` + `SUMMARY_RU.md`, Gate 3b numerical audit, and final push to this branch.

---

## 4. Directory Map (`experiments/e10_s05_async_guard/`)

| Path | Contents |
|---|---|
| `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` | This cross-agent handoff & instant-resume guide |
| `RESEARCH_PROTOCOL_V2.md` | Locked Research Protocol v2 (`1–2h` waves, `Astra 6.3 Ultra` + `Gemini` multi-wave spiral, 2-benchmark budget, content-only provenance) |
| `../E10-s05-async-policy-ledger.md` | Experiment card (`experiments/TEMPLATE.md` format) |
| `gap_analysis/sota_gap_matrix.md` | Literature deep research & gap analysis |
| `manifests/` | All `14` SHA-256 locked manifests (`MANIFEST_INDEX.json` `93b340ab...`) + `3` sealed v1 vaults (`vault_lock_s05*.json`) |
| `codex_audits/` | All `65` Gate 1 & Gate 2 read-only `Codex 6.3 Astra Max` audit prompts & verdicts |
| `checkpoints/` | Adapter configs, serving manifests, training summaries, `phase4a_status.json`, and `checkpoints_sha256_inventory.json` |
| `orchestration/` | `run_phase4c_test.py` (v1), `sglang_pod1_fixes.patch`, and `S05-Fast` 4-pod kit (`phase4_specs_v2.py`, `seal_vaults_v2.py`, `run_s05_fast_shard.py`) |
| `results/hardware_and_preflight/` | Phase 4B.1 4-arm NVML timing, sanitized `pod_hardware_spec.json`, pre-vault smokes, vault seal summary |
| `results/val_calibrate/` | All `5` `VAL_CALIBRATE` arms (`.jsonl.gz` raw + `gemma-3-12b-it` regraded + comparisons) |
| `results/test_runs/` | `phase4c_progress.json`, `completed_runs_metrics_snapshot.json`, all `8` completed 4-seed locked `TEST` runs (`.jsonl.gz` + summaries + `qwen8b_ad_O2_4B_regraded_episodes.jsonl.gz`) + `qwen8b_ad_B10_hard_s101_episodes.jsonl.gz` (`1,046/1,046`) |

---

## 5. Critical Pitfalls for Future Agents
1. **NEVER read latency percentiles from `*_summary.json["profile"]` on resumed runs (`resumed_prior_episodes > 0`):** Always aggregate `turn_profiles` directly across ALL episodes in `*_episodes.jsonl(.gz)`.
2. **Preserve frozen v1 commit `43f931d23f13b92095a6c563d288429a15896ce2`:** Keep v1 code verification on `43f931d2...`, `S05-Fast` code on `feat/sota-async-guard-s05-fast` (`4f856336...`), and archived results/papers on `feat/sota-async-guard-s05-results`.
3. **Never touch `async_authority_guard/baselines.py` past line `1690`** (content-filter trigger in some LLM tools).
4. **Public-repo hygiene:** Never commit live RunPod IPs, SSH ports, pod IDs, tokens, or binary `.safetensors` weights.
