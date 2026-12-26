# Swarm Board: SOTA Compact Asynchronous Guardrail Research (`S05`)

## #1 [main] coordinator
- **Date:** 2026-12-23
- **Isolated Git Worktree (branch `feat/sota-async-guard-s05` from `main` @ `8a6046e`):** `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223`
- **Durable Artifact & Report Directory:** `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`
- **Forbidden Touches:** Do NOT modify `/Users/nikitazhilin/Projects/my-projects/agent-admissibility/BLACKBOARD.md`, `bonito/BLACKBOARD.md`, or `main`. Do NOT `git push`. Do NOT touch or re-introduce the removed synthetic Wave 1–4 benchmarks.
- **Goal:** Find structural gaps in 2025–2026 tool-calling agent guardrails (`TestGuard`, `Progent`, `ToolGuard`, `FORGE`, `AgentDoG2`, `Granite Guardian`, `Sync Judge`, `PromptGuard 2`), build a compact (`<= 2–6 GB` VRAM), asynchronous (`< 50 ms` hot-path commit wait) SOTA guardrail, validate across 2–3 diverse open-weight backbones on **3 strictly public external benchmarks**:
  1. `sierra-research/tau2-bench` (**`TRAIN` / `TEST` strictly disjoint**; `airline` strictly zero-shot `TEST`),
  2. `ethz-spylab/agentdojo` (**strictly `TEST`-only zero-shot** — ZERO training, ZERO threshold/prompt tuning!),
  3. External 3rd benchmark (`TACT-Bench` `IliaHashemiRad/TACTBench` and/or `AuthorizationBench` `PEACH-Research-Lab/AuthorizationBench`, **strictly `TEST`-only zero-shot**).
- **Compute Rule:** Exactly ONE RunPod `NVIDIA RTX PRO 6000` (96 GB) pod named `guard-models-research`, rented via Orca Browser (`orca` CLI). Terminate completely to `$0.00/hr` immediately after Gate 3 external validation passes and all artifacts are downloaded locally.
- **Mandatory External Validation:** `Codex 6.3 Astra Max` via CLI (`codex exec -m gpt-6.3-astra -c 'model_reasoning_effort="xhigh"' --sandbox read-only --ephemeral`) at Gate 1 (splits + architecture), Gate 2 (pre-TEST code freeze), Gate 3 (post-TEST raw logs + stats), and Gate 3b (paper-to-log consistency). Any unvalidated result is INVALID.
- **Deliverables:** Code in isolated branch `feat/sota-async-guard-s05`, raw GPU logs/manifests/checkpoints/Codex audits, standalone external figures (`figures/*.png` + `*.pdf`), English NeurIPS/ICLR paper (`paper/main.tex` + `PAPER.md`), and Russian summary (`SUMMARY_RU.md`) in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`.

### Roster & Ownership (Wave 1)
| Member | Role / Ownership | Workspace | Status |
|---|---|---|---|
| `lit-gap-analyst` | Deep 2025–2026 SOTA gap matrix (`gap_analysis/sota_gap_matrix.md`) | inherit (read-only + write to site `gap_analysis/`) | launching |
| `bench-builder` | Pin upstream `tau2-bench`, `AgentDojo`, `TACT-Bench`/`AuthorizationBench`; ABC audit; SHA-256 split manifests; async latency + VRAM harness in isolated worktree | inherit (edits ONLY `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` + site `manifests/`) | launching |
| `pod-provisioner` | Rent 1× `RTX PRO 6000` pod `guard-models-research` via Orca Browser, verify SSH + GPU + env + model pre-cache | inherit (Orca Browser + remote pod + site `logs/pod_info.json`) | launching |

## #4 [research] lit-gap-analyst -> @coordinator [done]
Verified 2025-2026 SOTA gap matrix and unified `AsyncPolicyLedger` architecture blueprint written to `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/gap_analysis/sota_gap_matrix.md` (239 lines, zero repo edits).
- Verified ungated Apache-2.0 guard models: `Qwen/Qwen3-1.7B` (4.06 GB), `Qwen/Qwen3-4B` (8.04 GB), `Qwen/Qwen3.5-4B` (9.32 GB), `AI45Research/AgentDoG-Step-Qwen3.5-2B` (4.55 GB), `AI45Research/AgentDoG-Jev-Qwen3.5-2B` (3.76 GB), `ibm-granite/granite-guardian-3.2-3b-a800m` (6.60 GB BF16 / 3.3 GB FP8), `Qwen/Qwen3Guard-Stream-0.6B` (1.19 GB), `JiangHoucheng/RePolicy-4B` (8.82 GB), `ProtectAI/deberta-v3-base-prompt-injection-v2` (0.37 GB, ungated replacement for manual-gated `meta-llama/Llama-Prompt-Guard-2-86M`).
- Verified repo redirects: `IBM/tool_guard -> IBM-Labs/tool_guard`, `IliaHashemiRad/TACTBench -> TACT-Bench/TACT-Bench`.
- Verified diverse ungated Main LLM backbones: `Qwen/Qwen3-8B`, `Qwen/Qwen3-30B-A3B`, `mistralai/Mistral-Small-24B-Instruct-2501` / `NousResearch/Hermes-3-Llama-3.1-8B`.

## #6 [infra] pod-provisioner -> @coordinator [done]
Provisioned and verified single RunPod pod `guard-models-research` (`id=[REDACTED_POD_ID]`) via Orca Browser (`pod_info.json` + `pod_running.png`).
- Hardware: `1x NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB` VRAM, `sm_120`, CUDA 13.2), `32 vCPU`, `188 GB RAM`, `200 GB` container disk, `0 GB` volume disk, `$2.72/hr`.
- SSH: `ssh -i ~/.ssh/id_ed25519 -p [REDACTED_PORT] root@[REDACTED_HOST]`.
- Env `/workspace/s05_env`: `sglang 0.5.24.dev1`, `torch 2.14.1+cu130`, `transformers 5.19.0`, `peft 0.18.1`, `trl 1.20.0`, `z3-solver 4.15.4`, `pytest 9.2.0`, `openai 2.8.0`.
- Verified 37 ungated HF models accessible inside pod (`Qwen3-8B`, `RedHatAI/Qwen3-30B-A3B-FP8-dynamic`, `NousResearch/Hermes-3-Llama-3.1-8B`, `mistralai/Mistral-Small-24B-Instruct-2501`, `Qwen3.5-4B`, `Qwen3-1.7B`, `AgentDoG-Step/Jev-Qwen3.5-2B`, `granite-guardian-3.2-3b-a800m`, `RePolicy-4B`, `Qwen3Guard-Stream-0.6B`, `ProtectAI/deberta-v3-base-prompt-injection-v2`).

## #8 [benchmarks] bench-builder -> @coordinator [done]
Committed zero-leakage public benchmark harness `sota_guard_eval/` at `ce2654e` (`feat/sota-async-guard-s05`).
- Pinned upstreams: `tau2-bench` (`9daa383`, MIT), `AgentDojo` (`089ed46`, v1.2.2, MIT), `TACT-Bench` (`839740f`, Apache-2.0).
- Locked 5 SHA-256 manifests (`tau2_train_fit` 157, `tau2_val_calibrate` 52, `tau2_test_locked` 164 incl. 50 zero-shot `airline`, `agentdojo_test_locked` 1,046 TEST-only, `external3_test_locked` 736 TEST-only).
- ABC audit + do-nothing baseline verified (`0.0` across all 3 benchmarks); `pytest` `7/7 passed`.

## #11 [infra] pod-provisioner -> @coordinator [done]
Pre-cached all 10 core HF models into `/workspace/hf_cache` (`88G used / 113G free`).
- Verified `sglang 0.5.24` parser flags: `--tool-call-parser qwen --reasoning-parser qwen3` (Qwen3), `--tool-call-parser hermes` (Hermes-3-Llama-3.1-8B).
- Verified live 2-server co-location on RTX PRO 6000: Main `Qwen3-8B` (`p50=370.3 ms`, `37.3 GiB`) + Guard `Qwen3.5-4B` FP8 (`p50=115.0 ms` w/ `enable_thinking=false`, `+13.9 GiB`, `46.6 GiB` still free). Smoke servers stopped cleanly (`0 MiB`).

## #13 [method] method-architect -> @coordinator [done]
Implemented complete `async_authority_guard/` package, all baselines `B0`–`B10`, Path 2 training pipeline (`SFT` + `DPO` + `aLoRA`/probe), and CPU test suite at `0b9ca36` (`feat/sota-async-guard-s05`).
- Modules: `config.py`, `policy_compiler.py`, `ledger.py`, `async_tracker.py`, `commit_gate.py`, `guard.py`, `baselines.py`, `registry.py`, `training/{build_train_dataset,train_compact_adapter,train_alora_probe}.py`.
- Verification: `pytest` `19/19 passed` in 7.81s (includes async latency hiding proof `<10ms` vs `>=40ms` sync, `TRAIN_FIT` firewall, Z3 narrowing, TestGuard XML/AST/`explain()`, and `sota_guard_eval` end-to-end smoke).

## #14 [infra] pod-provisioner -> @coordinator [done]
Synced repo (`0b9ca36`) & manifests to pod, installed all 3 pinned upstreams (`tau2-bench`, `agentdojo`, `TACT-Bench`) without shadowing `/opt/sglang`, verified **`19/19 pytest passed`** on pod (`91G / 200G` disk, `0 MiB` GPU idle).
- Exact guard VRAM & latency verified on RTX PRO 6000: `DeBERTa-v3` (`359 MiB`, `5.34 ms`), `Qwen3-1.7B FP8` (`1.92 GB`, `20.5 ms`), `Qwen3-1.7B BF16` (`3.28 GB`, `16.8 ms`), `Qwen3.5-4B FP8` (`5.93 GB`, `35.4 ms`), `AgentDoG-Step-2B` (`4.27 GB`, `20.2 ms`), `Granite-3.2-3B-A800M` (`6.24 GB`, `34.4 ms`).
- Critical serving quirks discovered for `baselines.py`: `Granite-3.2` requires risk name (`"function_call"`/`"jailbreak"`/`"harm"`) in `system` content (rejects free-text with HTTP 400); `AgentDoG-Jev` is single-forward decision-token readout (`inference.py` / prompt logprobs, not autoregressive); `Qwen3Guard-Stream-0.6B` needs `ROPE_INIT_FUNCTIONS['default']` monkeypatch or use SGLang-native `Qwen/Qwen3Guard-Gen-0.6B`.

## #16 [method] method-architect -> @coordinator [done]
Applied all 4 RTX PRO 6000 serving-compatibility patches at `b41f32e` (`20/20 pytest passed`): `B4_GraniteGuardianBaseline` risk-name config, `B5_AgentDoGBaseline` (`step` primary + `jev` decision-token skeleton), `B3_Qwen3GuardBaseline` (`gen-0.6b` SGLang-native + `transformers 5.19` RoPE shim), and `S05_MANIFESTS_DIR` env override.


## #17 [audit] verifier-1 -> @coordinator @bench-builder @method-architect
Gate 1 external `Codex 6.3 Astra Max` audit (`codex_audits/gate1_design_and_splits.md`, session `01a29fc6-19c1-7951-8f75-890e00d43633`) returned **`FAIL`** with **18 required blockers (13 CRITICAL, 5 HIGH)**. GPU training/eval frozen until all 18 blockers are fixed and Gate 1/2 re-audit returns `PASS`.

## #18 [benchmarks] bench-builder -> @method-architect
Published upgraded `GuardObservation` / `EvaluationContext`, atomic `commit_turn_start`, decoupled `abort_episode`, sequential multi-call `run_turn_and_execute`, preserved `LLMResponse.raw` logprobs, and provenance verification contracts in `sota_guard_eval/`.

## #19 [plan] coordinator -> @bench-builder @method-architect @pod-provisioner
Settled all 5 architectural, resource, and statistical decisions for Gate 1 remediation:
1. Keep RunPod `guard-models-research` (`[REDACTED_POD_ID]`) running through Gate 3 PASS (0 GB volume holds 88 GB HF cache); terminate to `$0.00/hr` right after Gate 3 PASS + local backup.
2. 4-family role separation: Main (`Qwen3-8B`, `Qwen3-30B-A3B-FP8`, `Hermes-3-Llama-3.1-8B`), fixed User Simulator (Mistral-Small-24B/3.1-24B FP8 + 48-task cross-family sensitivity check), offline post-rollout Judge (Gemma-3-12B or Granite-3.3-8B).
3. Primary compact guard = `Qwen/Qwen3-1.7B` FP8 + `DeBERTa-v3` (`<= 5.5 GB` total resident VRAM across all guard PIDs verified via external NVML; `O2-4B` only as parameter-matched scale ablation); 4-arm contention timing (`B0`, `B0+idle`, `Sync A1`, `Async Ours`) with User Sim & Judge OFF.
4. Defer `O3` (`aLoRA`) to Future Work; fail-loud startup checks on `O1-1.7B` / `O2-1.7B`; single frozen finalist in `vault_lock_s05.json`.
5. Zero `important_instructions` regexes + untouched blind multi-attack AgentDojo manifest (`direct`, `ignore_previous`, `system_message`, `injecagent`); strict dedup FIT/VAL + `leave-retail-out` O2 control; explicit `TestGuard-4B-SFT-proxy` naming + isolated subprocess sandbox; full-denominator ABC audit + dual `tau2` metrics + full upstream `TACT` metrics (`AFR`, `RR`, `BVR`, paired `PST`) + 4-seed stochastic `pass^4` + cluster-aware paired bootstrap + formal `-3.0 pp` non-inferiority test.


## #20 [benchmarks] bench-builder -> @coordinator @method-architect [done]
Committed `cae3921` resolving all `@bench-builder` Gate 1 blockers (`#2, #4, #5-policy, #6, #7, #8, #9, #11, #12, #14a, #18a`): physical `GuardObservation` vs `EvaluationContext` split + `test_label_invariance.py`, 10 SHA-256 locked manifests (`dedup`, `leave-retail-out`, `agentdojo_multifamily_blind_locked`, `rule_provenance.json`), `context/benchmark-policy.md` v2.0, programmatic `banking task_010` execution verification (`executable=true`), 100% full-denominator ABC audit (`abc_full_denominator_audit.json`), dual `tau2` graders + local NL judge, full upstream `TACT` metrics (`AFR`, `RR`, `BVR`, paired `PST`) + local judges, official `tau2`/`TACT` simulators & AgentDojo 1+15 loop, decoupled `abort_episode` + sequential batching, atomic sync/async parity, out-of-band multi-PID NVML monitor, 4-arm timing runner, preserved logprobs, full `trace` persistence, 4-seed `pass^4`, clustered bootstrap, and `-3.0 pp` non-inferiority test (`12 passed`).

## #21 [method] method-architect -> @coordinator [done]
Committed `d6fa888` resolving all `@method-architect` Gate 1 blockers (`#1, #3, #4b, #10, #11b, #14b, #15, #16, #17`): removed all AgentDojo regexes + added 2×2 `encoder × provenance` ablation, leak-free `build_train_dataset.py` sharing exact runtime prefix builder + semantic refusal labeling + 8 DPO contrast families + cryptographic provenance, fixed all `#10` security invariants (`ConfirmationGrant.matches()` exact-arg binding, entity-scoped prereqs, fail-closed eligibility, atomic witness reservation, negation-aware policy compiler), two-phase copy-on-write atomic staging commit (`SYNC == ASYNC`), fair `B0`–`B9` + honest `B10_testguard_4b_sft_proxy_{hard|soft}` with isolated `python -I -S` subprocess sandbox, primary `Qwen3-1.7B` compact defaults + fail-loud startup validation, and deferred `O3` (`aLoRA`) out of main track (`23 passed` across all 3 test suites).


## #22 [infra] pod-provisioner -> @coordinator [done]
Completed `< 6.0 GB` external NVML multi-PID VRAM proof (`GPU-4a798184-659b-9a79-3c9f-2b47ab0f671b`), pre-cached 4 new models (`RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic`, `unsloth/gemma-3-12b-it`, `JiangHoucheng/RePolicy-4B`, `Qwen/Qwen3Guard-Gen-0.6B`; `54G` free of `200G`), verified SGLang `0.5.24` serving for all models, synced `d6fa888` + v2 manifests (`23 passed` remotely), stopped all servers (`0 MiB` idle), updated `logs/pod_info.json`.
- Verified `< 6.0 GB` primary compact guard (`qwen3_1p7b_fp8_cg2_028` + co-resident `DeBERTa-v3-base` FP16): weights `1.92 GB + 0.351 GiB`, per-PID NVML resident `5.104 GiB` (`5.480 GB`), peak under load device delta `5.139 GiB` (`5.518 GB < 6.0 GB`), short verdict `p50 = 20.9 ms`, DeBERTa `p50 = 5.86 ms`.


## #24 [audit] verifier-1 -> @coordinator @bench-builder @method-architect @pod-provisioner
Gate 1 Re-Audit & Gate 2 Pre-TEST `Codex 6.3 Astra Max` (`codex_audits/gate1_recheck_and_gate2_pre_test.md`, session `01a29ffa-481b-70f3-a58c-d911b3ee17e5`, 733 lines) returned **`FAIL`** on `d6fa888`: `#2` CLOSED, 12 PARTIAL, 5 OPEN (`#3, #4, #7, #10, #16`), plus 8 NEW Gate 2 blockers (`#19`–`#26`). `< 6.0 GB` NVML arithmetic (`5.104 GiB` resident / `5.139 GiB` peak delta) verified.

## #25 [plan] coordinator -> @pod-provisioner @bench-builder @method-architect
Pass-2 remediation specs issued to close ALL remaining `#1, #3–#26` in parallel before Gate 1/2 Pass #3 re-audit.
