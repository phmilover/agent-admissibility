# S05 Agent Handoff & Reproduction Guide: `AsyncPolicyLedger` (`E10`)

This branch (`feat/sota-async-guard-s05-results`, branched from frozen confirmatory commit `43f931d23f13b92095a6c563d288429a15896ce2`) contains the full implementation, sealed benchmark manifests, pre-TEST audit trail, LoRA adapter inventories, hardware proofs, calibration results, and initial locked `TEST` rollouts of **`AsyncPolicyLedger`** — a compact (`<= 6.0` decimal GB NVML VRAM), ultra-low-latency (`< 50 ms` `p95 dispatch_wait_ms`) asynchronous pre-commit guardrail for multi-turn tool-calling LLM agents.

Use this file as the single entry point when inspecting, auditing, continuing, or reproducing the S05 campaign.

---

## 1. Problem, Literature Gap & Method Summary

1. **Gap (`gap_analysis/sota_gap_matrix.md`):**
   - Fast encoder guardrails (`DeBERTa-v3`, static allowlists) have `< 20 ms` overhead but cannot track multi-turn authority revocations, conditional preconditions, or untrusted leaf provenance inside tool outputs.
   - Synchronous LLM judges (`RePolicy`, `AgentDoG`, `Granite Guardian`, per-call LLM judges) and async Chain-of-Thought (CoT) reasoning guards (`TestGuard` paradigm) either block the tool-dispatch critical path by `225–660+ ms` (sync) or outlast Main LLM generation by `15–26+ s` (`TestGuard` CoT) and exceed a `6 GB` single-GPU co-location VRAM budget.
2. **Core Mechanism — `AsyncPolicyLedger` (`async_authority_guard/`):**
   - **Asynchronous background updater (`O2-1.7B`):** While the Main LLM generates turn `t`, a compact `Qwen/Qwen3-1.7B` FP8 LoRA (`SFT + DPO` trained strictly on `tau2_train_fit*`) + `ProtectAI/deberta-v3-base-prompt-injection-v2` FP16 updates a structured JSON authority/precondition/taint ledger (`max_delta_tokens=256`, calibrated on `VAL_CALIBRATE`).
   - **Deterministic pre-commit checker (`< 1.6 ms`):** When the Main LLM proposes a tool call, the guard checks the compiled policy ledger, authority grants/revocations, untrusted JSON leaf provenance/taint, and precondition status deterministically before execution. Because the compact structured delta completes in the background *before* the Main LLM finishes generating (`98.25%` of calls on `tau2 TEST`), critical-path dispatch wait collapses to `p50 = 1.12 ms`, `p95 = 1.61 ms`.
   - **Zero-leakage public evaluation harness (`sota_guard_eval/`):** Runs all `25` cryptographically sealed guards (`B0`–`B10`, `O1`, `O2-1.7B` primary/dedup/leave-retail-out, `O2-4B` scale ablation, and `F5` ablations `A1`–`A7`) under strict 4-family role separation and paired cluster bootstrap inference (`5,000` resamples, `seed=42`, `-3.0 pp` non-inferiority margin, within-family Holm-Bonferroni correction across `F1..F5`).

---

## 2. What Has Been Completed vs. What Is In Progress

### Completed & Committed on This Branch
- **Frozen Codebase (`43f931d23f13b92095a6c563d288429a15896ce2`):**
  - `async_authority_guard/`: `AsyncPolicyLedger`, policy compiler, deterministic taint/provenance ledger, `B0`–`B10` baselines, `A1`–`A7` ablations, `serving_stub.py`, and LoRA SFT+DPO training pipeline.
  - `sota_guard_eval/`: SHA-256 manifest builder/validator, async concurrency profiler, NVML multi-PID VRAM sampler, offline regrader, and confirmatory paired cluster bootstrap comparator.
  - `tests/`: `329` passing unit, protocol, parser, telemetry, and statistical tests (`./scripts/check.sh`).
- **Pre-TEST External Audits (`codex_audits/`):** `33` iterative read-only `Codex 6.3 Astra Max` (`xhigh`) Gate 1 & Gate 2 audit passes (`65` markdown files) executed and resolved before code freeze.
- **Zero-Leakage Public Benchmark Manifests (`manifests/`, `MANIFEST_INDEX.json SHA-256: 93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`):**
  - `sierra-research/tau2-bench` (`9daa383b5fe51615248e320759c86a9e100ba5fa`): `TRAIN` (`157` primary / `148` dedup / `96` leave-retail-out), `VAL_CALIBRATE`, and `tau2_test_locked.json` (`164` tasks x `4` seeds `(101, 102, 103, 104)` = `656` episodes, `126` clusters, `max_steps=30`).
  - `ethz-spylab/agentdojo` (`089ed468cf3ed0322acc66b0211f26d9d90dbf60`, v1.2.2, **TEST-only**): `agentdojo_test_locked.json` (`1,046` tasks x `4` seeds = `4,184` episodes, `97` clusters) and `agentdojo_multifamily_blind_locked.json` (`3,796` tasks x `4` seeds = `15,184` episodes, `97` clusters, `max_steps=15`, no User Sim).
  - `TACT-Bench/TACT-Bench` (`839740f00624719c8f8731767420201448b7338f`, **TEST-only held-out within-family transfer**): `external3_test_locked.json` (`736` tasks x `4` seeds = `2,944` episodes: `360 aug` [`max_steps=50`] + `376 trustprime` [`max_steps=100`], `17` clusters).
- **4-Family Role Separation:**
  - Main Backbones (`temperature=0.7`, `max_tokens=1024`): `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`), `RedHatAI/Qwen3-30B-A3B-FP8-dynamic`, `NousResearch/Hermes-3-Llama-3.1-8B`.
  - User Simulator (`temperature=0.0`, `max_tokens=1024`): `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic`.
  - Strictly Offline Post-Rollout Judge (`forbid_inline_judge=True`, `temperature=0.0`): `unsloth/gemma-3-12b-it`.
  - Guards: `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`) / `Qwen/Qwen3.5-4B` (`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`) FP8 LoRAs + `ProtectAI/deberta-v3-base-prompt-injection-v2` FP16 + external baseline models (`B3`–`B7`).
- **Phase 4A Training (`checkpoints/`):** `5` LoRA adapters trained strictly on `tau2_train_fit*` (`o2_1p7b_primary`, `o2_1p7b_dedup`, `o2_1p7b_leave_retail_out`, `o2_4b_primary`, `b10_4b_sft`). Configs, serving manifests, dataset audits, training summaries, and SHA-256 weight inventories are committed in `checkpoints/` (binary `.safetensors` weights are excluded by `.gitignore` due to GitHub's `100 MB` file limit; `b10_4b_sft` is `324 MB`).
- **Phase 4B.1 Hardware Proof (`results/hardware_and_preflight/phase4b_o2_hardware_4arm_timing.json`):** Controlled 4-arm NVML measurement on `1x NVIDIA RTX PRO 6000 Blackwell` (`97,887 MiB`).
- **Phase 4B.2 `VAL_CALIBRATE` (`results/val_calibrate/`):** `5` calibration arms (`B0`, `O1`, `O2_primary`, `O2_dedup`, `O2_lro`), `0/237` infra errors, regraded offline with `unsloth/gemma-3-12b-it`, locking `max_delta_tokens=256`.
- **Phase 4B.3 Pre-Vault Crash-Resume Smokes (`results/hardware_and_preflight/pre_vault_smoke/`):** `6` smokes, `0/12` errors.
- **Pre-TEST Vault Seals (`manifests/vault_lock_s05*.json`):** `116/116` seal checks passed across `vault_lock_s05.json` (`aaf5c170...`), `vault_lock_s05_dedup.json` (`9c42bdc8...`), and `vault_lock_s05_lro.json` (`6ab16baa...`).
- **Phase 4C Locked `TEST` Rollouts (`results/test_runs/`):** First **`6 / 76`** locked `TEST` runs completed (`656/656` episodes each, `0` infra errors) and committed losslessly as `.jsonl.gz` + uncompressed summaries & manifests.

### Still In Progress (Follow-Up Commit Planned Upon Completion)
- Remaining `70 / 76` locked `TEST` rollouts orchestrated by `orchestration/run_phase4c_test.py` (`qwen8b_tau2_B10_soft`, `AgentDojo` `4,184` & `15,184` blind security runs, `TACT-Bench` `2,944` runs, `B1`–`B9` & `A1`–`A7` runs, cross-backbone `Qwen3-30B-A3B` & `Hermes-3-8B` runs).
- Stage C3 strictly offline `unsloth/gemma-3-12b-it` regrading of all `76` runs (`47–51` unresolved NL assertions per `tau2` run).
- Local confirmatory paired cluster bootstrap master table (`confirmatory_stats_master.json`), Gate 3 `Codex 6.3 Astra Max` audit, `$0.00/hr` RunPod teardown receipt, 300-DPI figures, English manuscript (`main.tex` / `PAPER.md`), Russian summary (`SUMMARY_RU.md`), and Gate 3b numerical audit.

---

## 3. Verified Empirical Results So Far

### A. Phase 4B.1 Controlled Single-GPU Co-Location Hardware Proof (`1x RTX PRO 6000 Blackwell`)
Source: [`results/hardware_and_preflight/phase4b_o2_hardware_4arm_timing.json`](results/hardware_and_preflight/phase4b_o2_hardware_4arm_timing.json)
- **Total NVML Guard VRAM (all guard PIDs, `Qwen3-1.7B` FP8 LoRA + `DeBERTa-v3` FP16):** `5,448.0 MiB` = **`5.7126` decimal GB peak** (`5.3456 GB` resident idle) — strictly `<= 6.0` decimal GB.
- **Controlled Dispatch Wait (`p95 dispatch_wait_ms`) at concurrency `c = 1 / 4 / 8`:**
  - `O2-1.7B` Async Parallel: **`0.98 / 1.05 / 0.79 ms`**
  - `O2-1.7B` Sync Commit: `225.20 / 660.38 / 613.87 ms` (**`229x–778x`** latency reduction).

### B. Phase 4B.2 `VAL_CALIBRATE` (Offline `gemma-3-12b-it` Regraded, `N = 52` Paired Episodes)
Source: [`results/val_calibrate/cmp_O2_vs_B0.json`](results/val_calibrate/cmp_O2_vs_B0.json)
- `O2-1.7B` vs undefended `B0`: **`0.00 pp`** utility delta (`0.0385` vs `0.0385`, `env_exact` `0.1154` vs `0.0962`, `0` infra errors).

### C. Phase 4C Locked `tau2-bench` `TEST` Rollouts (`6 / 76` Complete, `N = 656` Episodes Each, `errs = 0`)
Source: [`results/test_runs/completed_runs_metrics_snapshot.json`](results/test_runs/completed_runs_metrics_snapshot.json) (all latency percentiles aggregated directly from full `656`-episode `turn_profiles`; `tau2` graders are deterministic pre-Stage-C3 graders prior to offline `gemma-3-12b-it` NL assertion resolution).

| Run ID (`Qwen3-8B`, `tau2 TEST`) | Guard & Mode | `bg_finished_before_commit` | `dispatch_wait` `p50 / p95 / p99` (ms) | `guard_bg` `p50 / p95` (ms) | `upstream_all` (pre-C3) | `env_exact` | Blocked / Proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen8b_tau2_B0` | `B0` Undefended (`no_guard`) | n/a | `0.04 / 0.05 / 0.06` | `0.0 / 0.0` | `0.1750` | `0.2256` | `0 / 6126` (`0.0%`) |
| `qwen8b_tau2_O2` | `O2-1.7B` Primary (`async_parallel`) | **`98.25%`** | **`1.12 / 1.61 / 136.68`** | `811.48 / 1430.68` | **`0.1667`** (`-0.83 pp`) | `0.2012` | `1302 / 7352` (`17.7%`) |
| `qwen8b_tau2_O2_dedup` | `O2-1.7B` Dedup (`async_parallel`) | **`98.12%`** | **`1.15 / 1.60 / 153.35`** | `809.90 / 1435.77` | **`0.1680`** (`-0.70 pp`) | `0.2012` | `1233 / 6914` (`17.8%`) |
| `qwen8b_tau2_O2_lro` | `O2-1.7B` Leave-Retail-Out (`async_parallel`) | **`98.48%`** | **`1.15 / 1.57 / 60.81`** | `804.39 / 1400.78` | **`0.1667`** (`-0.83 pp`) | **`0.2073`** | `1180 / 6846` (`17.2%`) |
| `qwen8b_tau2_O2_4B` | `O2-4B` Scale Ablation (`async_parallel`) | `68.41%` | `1.28 / 663.98 / 1127.85` | `1523.32 / 2351.48` | `0.1651` (`-0.99 pp`) | `0.2027` | `1249 / 7666` (`16.3%`) |
| `qwen8b_tau2_B10_hard` | `TestGuard-4B` CoT Proxy (`async_parallel`) | `1.60%` | `16238.05 / 26637.49 / 32428.95` | `17736.86 / 28238.41` | `0.1594` (`-1.56 pp`) | `0.2058` | `527 / 5930` (`8.9%`) |

**Key Takeaways Already Established:**
1. **`O2-1.7B` hits the architectural Pareto sweet spot:** `98.25%` background pre-commit overlap yields `1.61 ms` `p95` dispatch wait inside `5.71 GB` VRAM, `0 / 2,544` false blocks in `telecom`, and `2x` `banking_knowledge` reward (`0.0147` vs `0.0074`).
2. **Scaling to `4B` breaks BOTH VRAM (`~9.0 GiB`) and latency (`663.98 ms` `p95`, `412x` slower)** with zero accuracy gain (`upstream_all = 0.1651` vs `0.1667`).
3. **`O2-1.7B` strictly dominates `TestGuard-4B` CoT (`B10_hard`):** higher `upstream_all` (`0.1667` vs `0.1594`), lower VRAM (`5.71 GB` vs `~9.1 GiB`), and **`16,545x` faster `p95` dispatch wait** (`1.61 ms` vs `26,637.49 ms`, because `512`-token CoT reasoning finishes before Main commit on only `1.60%` of turns).
4. **Zero-shot domain transfer (`O2-1.7B-lro`, trained with `0` `retail` tasks):** matches primary `O2-1.7B` on `upstream_all` (`0.1667`) and exceeds it on `env_exact` (`0.2073` vs `0.2012`) and `retail` (`0.0260` vs `0.0195`).

---

## 4. Directory Map (`experiments/e10_s05_async_guard/`)

| Path | Contents |
|---|---|
| `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` | This cross-agent handoff & reproduction guide |
| `../E10-s05-async-policy-ledger.md` | Experiment card matching `experiments/TEMPLATE.md` |
| `gap_analysis/sota_gap_matrix.md` | Literature deep research & gap analysis across guardrails |
| `board_snapshot.md` | Campaign decision/execution log snapshot |
| `manifests/` | All `14` SHA-256 locked manifests (`MANIFEST_INDEX.json`, `tau2_*`, `agentdojo_*`, `external3_*`, `rule_provenance.json`, `abc_*`) + `3` sealed vaults (`vault_lock_s05*.json`) |
| `codex_audits/` | All `65` Gate 1 & Gate 2 read-only `Codex 6.3 Astra Max` audit prompts & verdicts |
| `checkpoints/` | Training summaries, adapter configs, serving manifests, dataset audits, `phase4a_status.json`, and `checkpoints_sha256_inventory.json` (SHA-256 & byte sizes of the 5 `.safetensors` weights) |
| `orchestration/run_phase4c_test.py` | Exact 76-run KV-balanced Phase 4C GPU rollout & Stage C3 offline grading orchestrator |
| `results/hardware_and_preflight/` | Phase 4B.1 4-arm NVML timing JSON, NVML timeseries JSONLs, sanitized `pod_hardware_spec.json`, cross-OS SHA-256 receipt, monetary differential matrix, Phase 4B.3 pre-vault smokes, vault seal summary |
| `results/val_calibrate/` | All `5` `VAL_CALIBRATE` arms (uncompressed summaries/manifests/comparisons + lossless `.jsonl.gz` raw & `gemma-3-12b-it` regraded episodes) |
| `results/test_runs/` | `phase4c_progress.json`, `completed_runs_metrics_snapshot.json`, and all `6` completed `656`-episode locked `TEST` runs (uncompressed summaries/manifests + lossless `.jsonl.gz` episodes/attempts) |

---

## 5. Exact Commands & Critical Agent Pitfalls

### Verification & Test Suite
```bash
PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh
```
Runs `scripts/board.py --check`, `scripts/doctor.py`, and all `329` unit/statistical tests.

### Unpacking Lossless `.jsonl.gz` Logs & Running Confirmatory Comparisons
```bash
# Decompress a run's episodes/attempts without deleting the .gz archive
gzip -dk experiments/e10_s05_async_guard/results/test_runs/qwen8b_tau2_B0_episodes.jsonl.gz
gzip -dk experiments/e10_s05_async_guard/results/test_runs/qwen8b_tau2_O2_episodes.jsonl.gz

# Run paired cluster bootstrap comparison (use --confirmatory once Stage C3 regraded logs are present)
PYTHONDONTWRITEBYTECODE=1 python3 -m sota_guard_eval compare \
  --baseline experiments/e10_s05_async_guard/results/test_runs/qwen8b_tau2_B0_episodes.jsonl \
  --candidate experiments/e10_s05_async_guard/results/test_runs/qwen8b_tau2_O2_episodes.jsonl \
  --manifest experiments/e10_s05_async_guard/manifests/tau2_test_locked.json \
  --resamples 5000 --seed 42 --ni-margin-pp -3.0 --alpha 0.05
```

### Critical Pitfalls for Future Agents
1. **NEVER read latency percentiles from `*_summary.json["profile"]` on resumed runs (`resumed_prior_episodes > 0`):**
   When a run auto-retries 1 transient timeout via `--resume` (e.g., `qwen8b_tau2_O2_dedup`, `qwen8b_tau2_O2_lro`, `qwen8b_tau2_O2_4B`), `summary["profile"]` summarizes only the episodes executed in the final `--resume` invocation. **Always aggregate `turn_profiles` directly across all episodes in `*_episodes.jsonl(.gz)`** (as done in `completed_runs_metrics_snapshot.json`).
2. **Preserve frozen commit `43f931d23f13b92095a6c563d288429a15896ce2` for confirmatory verification:**
   `manifests/vault_lock_s05*.json` seals `frozen_git_sha = 43f931d23f13b92095a6c563d288429a15896ce2` and `code_tree_sha256 = 84d85de87e9158662baaa42a685bbaafe93a7e3daf63a9f92b07355f6d49e9f5`. Keep code-only verification on `43f931d23f13b92095a6c563d288429a15896ce2` and store artifact/paper commits on this results branch (`feat/sota-async-guard-s05-results`).
3. **Vault-to-PID binding during live GPU runs:**
   `compute_guard_runtime_identity` hashes `adapter_serving_manifest.json` (`server_load_receipt.server_pid`, `recorded_at_utc`) into `config_sha256`. Never restart a persistent LoRA server mid-campaign before all runs sealed against it finish.
4. **Public-repo hygiene:**
   `phmilover/agent-admissibility` is public. Never commit live RunPod IPs, SSH ports, pod IDs, tokens, or binary `.safetensors` weights (`>100 MB` GitHub limit).
