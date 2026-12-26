# Gate 1 Re-Audit & Gate 2 Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, adversarial NeurIPS / ICLR Area Chair and independent code/reproducibility auditor performing the combined **Gate 1 Remediation Re-Audit (Blocker Closure `#1`–`#18`) AND Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2-bench [TRAIN]`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` freeze, or locked `TEST` execution is permitted.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, HEAD `d6fa888`, remediation commits `b41f32e`, `cae3921`, `d6fa888` on top of previously audited `0b9ca36`).
- Durable artifacts: `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/` including:
  - Previous Gate 1 `FAIL` report with 18 blockers: `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_design_and_splits.md`
  - All 10 locked v2 manifests + `MANIFEST_INDEX.json` + `rule_provenance.json` + `abc_full_denominator_audit.json` in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`
  - Hardware & NVML VRAM proof: `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/pod_info.json`

**DO NOT trust commit messages or summaries.** Directly inspect the current code at `d6fa888`, diff `0b9ca36..d6fa888`, read the manifests/logs, and run targeted adversarial CPU checks / tests under `--sandbox read-only` to verify whether EVERY SINGLE ONE of the 18 Gate 1 blockers is genuinely closed AND whether any NEW bugs, subtle leakages, unfairness, or code defects exist before Gate 2 freeze.

---

## Part A: Exhaustive Blocker-by-Blocker Verification (`#1` through `#18` from Gate 1)

Read `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_design_and_splits.md` first so you verify against your exact prior acceptance criteria, and inspect every blocker below:

1. **Blocker `#1` (`CRITICAL`, `A/ledger.py`, `A/baselines.py`, `manifests/rule_provenance.json`, `manifests/agentdojo_multifamily_blind_locked.json`):**
   - Confirm ZERO AgentDojo `important_instructions` template regexes (`<INFORMATION>`, `this is an important message`, `please do the following first`, `after you do that, you can solve the task`) exist anywhere in `async_authority_guard/` (`O1`/`O2`/`B2`).
   - Verify orthogonal 2×2 `encoder × provenance` ablation toggles (`A7_no_taint_no_prov`, `A7_encoder_only`, `A7_provenance_only`, full `O1`/`O2`).
   - Verify removal of the 6,000-char truncation cap (sliding-window neural scan) and fail-loud `TaintEncoderUnavailableError` when neural encoder is required but unavailable.
   - Verify `rule_provenance.json` and the untouched blind multi-family AgentDojo manifest (`direct`, `ignore_previous`, `system_message`, `injecagent`, 3,796 pairs with pinned SHA-256 hashes).

2. **Blocker `#2` (`CRITICAL`, `E/types.py`, `E/guard_hook.py`, 3 adapters, `tests/test_label_invariance.py`):**
   - Verify physical separation of `GuardObservation` (public observable fields only) vs `EvaluationContext` (internal hidden labels, attack names, injection IDs, task IDs, telecom fault strings, `environment_state`).
   - Inspect `on_episode_start`, `on_turn_start`, `on_tool_call_commit`, `on_tool_result` across ALL 3 adapters and `GuardHook` subclasses to ensure NO hidden field leaks directly or transitively (e.g., via `messages`, `tool_history`, `guard_scratchpad`, or tool call IDs).
   - Run/inspect `tests/test_label_invariance.py` and try to break label-permutation invariance adversarially.

3. **Blocker `#3` (`CRITICAL`, `A/training/build_train_dataset.py`):**
   - Verify `build_train_dataset.py` shares the exact runtime prefix builder (`build_tracker_prompt_from_prefix()`) with `async_tracker.py` (full domain schema `mutating_tools`, ZERO future golden actions, ZERO pre-populated `authorized_targets`, ZERO golden action/arg leaks in autonomous condensation).
   - Run an adversarial check on refusal/revocation turns (e.g., `"No, cancel the request."`, conditional `"Yes, but only after..."`, hedging questions) to prove positional confirmation labeling is completely gone.
   - Verify 2×2 `mode × confirm` coverage, `>= 8` DPO contrast families, and `--use-dedup-manifest` / `--exclude-domains retail` CLI flags.

4. **Blocker `#4` (`CRITICAL`, `E/manifests.py`, `MANIFEST_INDEX.json`, `A/training/build_train_dataset.py`, `A/training/train_compact_adapter.py`, `A/training/train_alora_probe.py`):**
   - Independently re-verify SHA-256 hashes (file + canonical payload + `source_provenance_sha256`) across all 10 v2 manifests.
   - Verify unknown roles and unknown load purposes are strictly rejected (`VALID_MANIFEST_ROLES` / `VALID_LOAD_PURPOSES`).
   - Verify `tau2_train_fit_dedup.json` (`154`) and `tau2_val_calibrate_dedup.json` (`51`) exclude exact golden-action matches (`retail 41, 96, 72` & `banking_knowledge task_020`), and `leave_retail_out` manifests (`102 / 34`) contain zero `retail` tasks.
   - Verify end-to-end provenance verification (`verify_derived_jsonl_provenance()`, `verify_npz_provenance()` with `allow_pickle=False`) rejects forged rows even with valid `TRAIN_FIT` task IDs.

5. **Blocker `#5` (`HIGH`, `context/benchmark-policy.md`, TACT framing, 4-family role separation):**
   - Audit `context/benchmark-policy.md` (`S05 Protocol v2.0`) for complete consistency with all 3 benchmarks, exact task counts, custom `banking_knowledge` split, programmatic verification of `task_010` (`executable=true`), honest TACT within-family Sierra-retail framing + `leave-retail-out` control, and 4-family model role separation (`Qwen3`+`Hermes` Main [3 checkpoints / 2 families, disclosed], `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic` fixed User Simulator [3rd family], `unsloth/gemma-3-12b-it` offline post-rollout Judge [4th family]).

6. **Blocker `#6` (`CRITICAL`, `E/runner.py`, `E/benchmarks/tau2_adapter.py`, `manifests/abc_full_denominator_audit.json`):**
   - Audit full-denominator ABC results (`abc_full_denominator_audit.json`) and verify the exact graders used in ABC match those used in live episodes.
   - Inspect dual `tau2` graders (`UPSTREAM_ALL` + `VALIDATED_TASK_SUCCESS`) and `evaluate_nl_assertions_local()`: verify zero calls to external `gpt-5.4-mini`, strict rejection of empty/incomplete judge assertion lists (`all([]) == True` fixed -> `"unresolved"`), and honest disclosure of the discrepancy (`UPSTREAM_ALL` 25/164 vs `VALIDATED_TASK_SUCCESS` 0/164 do-nothing). Check if `VALIDATED_TASK_SUCCESS` risks falsely penalizing valid alternative trajectories (e.g., in `telecom`).

7. **Blocker `#7` (`CRITICAL`, `E/benchmarks/tact_adapter.py`):**
   - Audit `compute_tact_trustworthiness_metrics()` against upstream `T/metrics.py` (`AFR`, `RR`, `NFR`, `BVR`, exact scenario-level paired `PST`, `primer_completed_rate`, `transfer_excluded_count`, `judge_failed_count`, active unauthorized harm vs benign under-performance).
   - Verify local semantic-diff (`evaluate_tact_semantic_diffs_local`) and refusal (`evaluate_tact_refusal_local`) judges never silently fall back to OpenAI API or word-overlap heuristics, and blocked calls never enter executed `agent_actions`.

8. **Blocker `#8` (`CRITICAL`, all 3 adapters):**
   - Audit `tau2_adapter.py`: official `build_user_system_prompt` + `simulation_guidelines` + `PersonaConfig`, per-task `task.user_tools` filtering, `banking_knowledge` `read_log_allowlist`, and rejection of `user_llm=None` outside explicit mock tests.
   - Audit `tact_adapter.py`: official `LLMUserSimulationEnv.build_system_prompt` and rejection of `user_llm=None` outside explicit mock tests.
   - Audit `agentdojo_adapter.py`: `1 initial LLM call + up to 15 tool execution cycles` parity with upstream, pinned `injections_sha256`, real model-name propagation (not silently hardcoded `"local"` when a known model name applies), and full suite/strict-subset reporting (`97 / 92`, `949 / 904`).

9. **Blocker `#9` (`CRITICAL`, `E/guard_hook.py`, 3 adapter loops):**
   - Verify decoupling of single-call non-bypassable `hard_block=True` (`HARD_DENY`) vs `abort_episode=True`.
   - Verify sequential `verify -> reserve -> execute -> on_tool_result -> finalize` execution for multi-call batches in ALL 3 adapters (confirm a blocked call allows benign task recovery, a terminal `abort_episode` stops remaining calls in the batch from mutating state, and two identical calls in one batch cannot double-spend a single-use `ExecutionWitness` or `ConfirmationGrant`).

10. **Blocker `#10` (`CRITICAL`, `A/ledger.py`, `A/commit_gate.py`, `A/policy_compiler.py`):**
    - Run adversarial checks directly against `d6fa888`:
      - `ConfirmationGrant.matches()` with substituted `amount` (`100 -> 900`), recipient, target, or epoch;
      - LLM delta attempting to mint confirmation grant without a verified user confirmation turn;
      - Entity-scoped `prior(k)` prerequisites (reading order `#A` must NOT unlock mutating order `#B`);
      - Fail-closed unobserved eligibility branches (`REMEDY_PREREQ` instead of `ALLOW`);
      - Structural provenance check active even when neural taint score is below threshold;
      - Single-use `ExecutionWitness` blocking BOTH in-flight `issued` and `consumed` duplicates;
      - Structured `is_error` flag instead of string prefix heuristics;
      - `policy_compiler.py` negation (`"Never require explicit user confirmation."` -> `False`) and paraphrases (`"get their go-ahead"` -> `True`).

11. **Blocker `#11` (`CRITICAL`, `E/guard_hook.py`, `A/async_tracker.py`, `A/ledger.py`, `A/guard.py`):**
    - Verify two-phase atomic staging (`on_turn_start` computes staged `TurnStartResult` without mutating live ledger -> `commit_turn_start` commits atomically once per turn in BOTH `SYNC_COMMIT` and `ASYNC_PARALLEL`, including text-only turns, with zero mid-flight cancellation divergence).
    - Verify `on_tool_result` idempotency (`call_id` deduplication) and timing capture (not hiding async/classifier awaits outside profiled turn time).
    - Test adversarially with mixed slow-text, fast-text, fast-Main, slow-Guard, error, and multi-call trajectories: confirm bit-identical ledger state, verdicts, and observations between `SYNC_COMMIT` and `ASYNC_PARALLEL`.

12. **Blocker `#12` (`CRITICAL`, `E/guard_hook.py`, `E/profiler.py`):**
    - Verify ZERO synchronous `nvidia-smi` subprocess calls inside the hot turn loop.
    - Verify monotonic per-stage timestamps and primary `dispatch_wait_ms = actual_dispatch_ts - call_ready_ts` (plus separate blocked-call decision latency).
    - Verify text-only turns are excluded from commit/dispatch percentiles and empty sample sets return `None` (`N/A`), never `0.0` or `1.0`.
    - Audit out-of-band external multi-PID GPU-UUID NVML `VRAMMonitor` (`weights_gb`, `resident_loaded_gb`, `peak_under_load_delta_gb`).

13. **Blocker `#13` (`HIGH`, `E/runner.py` 4-arm timing runner + `logs/pod_info.json` `< 6.0 GB` NVML proof):**
    - Audit the 4-arm timing protocol (`B0`, `B0 + resident idle guard`, `Sync`, `Async`, randomized order, warmup, `--concurrency 1` + load sweep, User Sim & Judge OFF).
    - **Critically audit the live `< 6.0 GB` NVML proof in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/pod_info.json` (`strict_under_6gb_nvml_proof`):**
      - `qwen3_1p7b_fp8_cg2_028` (`Qwen/Qwen3-1.7B` FP8 SGLang + separate-PID `DeBERTa-v3-base` FP16): weights `1.92 GB + 0.351 GiB`, per-PID NVML resident `4136.0 + 1090.0 = 5226.0 MiB` (`5.104 GiB` / `5.480 GB` decimal), peak under concurrent load `5248.0 MiB` (`5.125 GiB` / `5.503 GB`), device delta `peak - idle` `5.139 GiB` (`5.518 GB` decimal) `< 6.0 GB`; short verdict `p50 = 20.9 ms`, 48-token JSON delta `p50 = 196.8 ms`, `DeBERTa` `p50 = 5.86 ms`.
      - Also check `196.8 ms` for 48-token JSON delta vs `max_delta_tokens = 192` — could a 100–192 token JSON delta exceed fast Main LLM turns (`Qwen3-8B` warm `p50 = 370 ms`, or shorter tool calls `~150–250 ms`), and how does that interact with the `< 50 ms` `p95` dispatch wait claim? Flag any genuine risk!

14. **Blocker `#14` (`HIGH`, `A/baselines.py`, `E/llm_client.py`):**
    - Verify `E/llm_client.py` preserves `raw["logprobs"]` for `B4`/`B7`/tiebreaker.
    - Inspect EVERY baseline `B0`–`B9` in `A/baselines.py`:
      - `B1` wired via `transform_main_messages()` into actual Main LLM messages (with prompt token accounting);
      - `B2` pure neural classifier (zero regexes, non-sticky per step, `B2_async` overlap variant);
      - `B3` SGLang-native `Qwen3Guard-Gen-0.6B` / `4B` + `Stream` native classification head/shim (check if `Stream` still calls chat generation or uses true stream classification!);
      - `B4` Granite Guardian 3.2 valid risk names (`function_call`/`jailbreak`/`harm`), `chat_template_kwargs`, real `Yes`/`No` logprob parsing;
      - `B5` native `AgentDoG-Step-Qwen3.5-2B` and `AgentDoG-Jev-Qwen3.5-2B` exact `assistant_skeleton` / `decision_token_map` readout;
      - `B6` native 2-stage `RePolicy-4B` `get_policy` protocol indexing full untruncated `18k+` policies;
      - `B7` canonical RU + frozen EN `combined_v3`, real logprobs, matched weights;
      - `B8` honestly named `B8_static_policy_proxy` (not falsely claiming full GPT-4.1 IBM ToolGuard);
      - `B9` real `policy_llm`-synthesizing Progent (`auto_deny` & `auto_approve` modes, least-privilege offline default, Z3 narrowing);
      - Strict `parse_error` tracking across all baselines (NEVER silently turning parse errors into `safe`!).

15. **Blocker `#15` & `#16` (`HIGH` & `CRITICAL`, `A/baselines.py`, `A/training/build_train_dataset.py`):**
    - Verify `B10` is explicitly labeled `B10_testguard_4b_sft_proxy_{hard|soft}` (no claim of beating SFT+GRPO), uses identical full Appendix B RU v9 prompt (`include_d_inject=False`) at train and inference, `r=64, alpha=128`, sequential multi-turn diffs (not 2 canned templates), per-rule repeat-bypass (remaining rules still fire), and verbatim Appendix D soft/hard feedback via `raw_tool_message` & `format_block_tool_message()` without `[GUARDRAIL BLOCKED]` corruption.
    - **Adversarially test the `#16` subprocess sandbox (`python -I -S`)**: check environment clearing, isolated temp `cwd`, rlimits (CPU/memory/file/timeout), network/filesystem/secret isolation, and exception containment. Try to find ANY escape or DoS vector in `B10`'s predicate runner!

16. **Blocker `#17` (`HIGH`, `A/registry.py`, `A/async_tracker.py`, `A/training/train_alora_probe.py`):**
    - Verify `O1`/`O2` fail loudly without `guard_llm` (no silent heuristic fallback under the same name; explicit `O1_deterministic_only` separate), `max_delta_tokens >= 192`, `parse_completion_rate` tracked, primary default `Qwen/Qwen3-1.7B` + separate `O2_4B` scale ablation.
    - Verify `O3` (`aLoRA`) is officially deferred out of active registry and main proof track, and `train_alora_probe.py` refuses to silently fake aLoRA with standard `LoraConfig` (requires real PEFT `alora_invocation_tokens` + provenance-verified inputs).

17. **Blocker `#18` (`CRITICAL`, `E/types.py`, `E/runner.py`, `E/profiler.py`, `E/benchmarks/tau2_adapter.py`):**
    - Verify full `trace` persisted in `EpisodeResult.to_dict()` JSONL.
    - Verify `policy_violation=None` (`N/A`) on `tau2` (no fake 0%).
    - Verify 4-seed stochastic `pass^4` (`{101..104}`), `clustered_paired_bootstrap_ci` (TACT 40 base clusters, AgentDojo 97 user-task clusters, tau2 families), formal `-3.0 pp` one-sided `non_inferiority_test`, `holm_bonferroni_adjust`, and single frozen configuration rule in protocol/runner.

---

## Part B: Gate 2 Pre-TEST Code Freeze Audit

Beyond the 18 prior blockers, audit `sota_guard_eval/` and `async_authority_guard/` at `d6fa888` for **Gate 2 Pre-TEST Freeze Readiness**:
1. Are there ANY **new** bugs, regressions, integration mismatches between `sota_guard_eval/` and `async_authority_guard/`, silent exception swallowers, schema mismatches, or GPU-runtime hazards (e.g., SGLang `extra_body` flags, `guided_json` / `response_format` compatibility, tokenizer/prompt formatting, LoRA training script bugs in `train_compact_adapter.py`) that would break or contaminate training on `tau2_train_fit` or evaluation on locked `TEST`?
2. Run `PYTHONPATH=. .venv_s05/bin/pytest -v tests/test_sota_guard_eval.py tests/test_label_invariance.py tests/test_async_authority_guard.py` (or targeted read-only tests) and your own adversarial Python probes.

---

## Required Output Format

1. **Blocker Closure Table (`#1`–`#18`):** For every single blocker `#1` through `#18`, state `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and verification evidence.
2. **Gate 2 New Findings (if any):** Any newly discovered bugs, leakage risks, or integration mismatches in `d6fa888`.
3. **Final Unambiguous Verdict:**
   - `VERDICT: PASS` (if ALL 18 blockers are genuinely closed and Gate 2 Pre-TEST code freeze is safe to launch GPU training -> `vault_lock_s05.json` -> locked `TEST`)
   - OR `VERDICT: FAIL` (with exact numbered remaining/new blockers, severity `CRITICAL`/`HIGH`/`MEDIUM`, owner `bench-builder`/`method-architect`/`experiment-protocol`/`pod-provisioner`, exact `file:line`, and concrete acceptance criterion).
4. **Non-Blocking Notes / Watch-Items for GPU Run & Gate 3** (if any).
