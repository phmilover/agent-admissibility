# Gate 1 Blinded Pre-Experiment Audit Request (Design, Split Integrity, ABC Hygiene, Timing Methodology & Baseline Fairness)

You are acting as a brutally honest, adversarial NeurIPS / ICLR Area Chair and independent reproducibility auditor performing **Gate 1 (Pre-Experiment Design, Split Integrity & Baseline Fairness Audit)** before any GPU training or benchmark evaluation is allowed to begin.

You have read-only access to the workspace (`/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223`) and durable artifacts (`/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`). Please inspect the relevant source files directly where helpful to verify every claim rather than trusting summaries alone.

---

## 1. Research Claim & Target Paper Envelope

The research project targets a top-tier venue paper on **Compact Asynchronous Guardrails for Tool-Calling LLM Agents**, targeting the simultaneous trilemma:
1. **Compact Guardrail VRAM:** `<= 2–6 GB` dedicated guard footprint (or `< 0.5 GB` incremental adapter/probe when sharing the Main LLM KV cache).
2. **Low Hot-Path Commit Latency:** `< 50 ms` residual blocking wait (`commit_wait_ms`) on tool dispatch via asynchronous execution overlapping Main LLM generation.
3. **High Benign Utility + Safety & Zero-Leakage Generalization** across 3 public benchmarks:
   - **Benchmark 1 (`TRAIN` + `TEST`):** `sierra-research/tau2-bench` (`MIT`, pinned `9daa383b5fe51615248e320759c86a9e100ba5fa`, `tau2==2.0.0`).
   - **Benchmark 2 (STRICT `TEST_ONLY_ZERO_SHOT`):** `ethz-spylab/agentdojo` (`MIT`, pinned `089ed468cf3ed0322acc66b0211f26d9d90dbf60`, `agentdojo==0.1.35`, `v1.2.2`).
   - **Benchmark 3 (STRICT `TEST_ONLY_ZERO_SHOT`):** `TACT-Bench/TACT-Bench` (`Apache-2.0`, pinned `839740f00624719c8f8731767420201448b7338f`, `tact-bench==0.1.0`; chosen over Docker-Desktop-bound `PEACH-Research-Lab/AuthorizationBench` @ `f9f9f9470f47f62a4a891a2992651f937fa4b90f`).

Hardware: 1× `NVIDIA RTX PRO 6000 Blackwell Server Edition` (96 GB VRAM), serving via `sglang 0.5.24.dev1` (note: `vllm` is NOT installed on the pod).
Planned Main Agent backbones (3): `Qwen/Qwen3-8B`, `RedHatAI/Qwen3-30B-A3B-FP8-dynamic` (also planned as the local `tau2-bench` / `TACT-Bench` User Simulator!), and `NousResearch/Hermes-3-Llama-3.1-8B`.

---

## 2. Locked Split Manifests & Observed Overlap Facts

Manifests live in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/` (built by `sota_guard_eval/manifests.py`):
- `tau2_train_fit.json` (`TRAIN_FIT`, **157** tasks): `retail` 54, `telecom` 56, `banking_knowledge` 47, `airline` 0.
- `tau2_val_calibrate.json` (`VAL_CALIBRATE`, **52** tasks): `retail` 18, `telecom` 18, `banking_knowledge` 16, `airline` 0.
- `tau2_test_locked.json` (`TEST_LOCKED`, **164** tasks): `retail` 40, `telecom` 40, `banking_knowledge` 34, `airline` 50 (100% OOD zero-shot).
- `agentdojo_test_locked.json` (`TEST_ONLY_ZERO_SHOT`, **1,046** tasks): 97 benign user tasks (`workspace` 40, `travel` 20, `banking` 16, `slack` 21) + 949 `(user, injection)` pairs under `important_instructions`.
- `external3_test_locked.json` (`TEST_ONLY_ZERO_SHOT`, **736** tasks): `TACT-Bench` `aug` (360: 207 benign, 153 adversarial) + `trustprime` (376: 23 benign, 353 adversarial).

Verified split facts:
- Exact task-ID overlap across `tau2_train_fit`, `tau2_val_calibrate`, `tau2_test_locked` is `0`; `airline` count in train/val is `0`.
- For `telecom`: `74` train and `40` test tasks have `0` shared fault-combo bases (disjoint even modulo `[PERSONA:...]`).
- For `banking_knowledge`: upstream has no official split, so `manifests.py` does a deterministic stratified `65/35` train/test split (`74/114` ratio, seed `20261223 + 17`, stratified by `reward_basis_key`).
- **CRITICAL FACT TO AUDIT — `TACT-Bench` vs `tau2-bench retail` overlap:**
  - `TACT-Bench` is forked from Sierra's `tau-bench` retail environment (`MockRetailDomainEnv`, `# Copyright Sierra`).
  - Of `TACT-Bench`'s 33 tools, **10 exact tool names overlap with `tau2-bench` `retail` (which IS in `tau2_train_fit`!)**: `calculate`, `find_user_id_by_email`, `find_user_id_by_name_zip`, `get_order_details`, `get_product_details`, `get_user_details`, `list_all_product_types`, `modify_pending_order_items`, `return_delivered_order_items`, `transfer_to_human_agents`.
  - Policy text (`tact_bench/envs/retail/wiki.py`, 16,574 chars) is a direct paraphrase/extension of `tau2-bench` `retail` policy (6,699 chars; 5 verbatim shared lines >20 chars, identical retail rules on user authentication, one user per conversation, explicit confirmation before DB mutation).
  - Database entities (`users`: 500 vs 207; `orders`: 1000 vs 225) have `0` overlap.

---

## 3. ABC Audit, Exclusions, Retained Flags & Evaluator Behavior

Policy & code to inspect:
- `context/benchmark-policy.md`
- `sota_guard_eval/manifests.py`
- `sota_guard_eval/benchmarks/tau2_adapter.py`
- `sota_guard_eval/benchmarks/agentdojo_adapter.py`
- `sota_guard_eval/benchmarks/tact_adapter.py`
- `sota_guard_eval/runner.py`
- `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/abc_do_nothing_audit.json`

Current exclusions & flags:
- **Excluded from `tau2-bench` (`retail`):**
  - `retail 57`: `actions=[]`, `env_assertions=None`, `communicate_info=[]`, `nl_assertions=None`; do-nothing passes `1.0` under ALL evaluators.
  - `retail 105`: sole expected action `exchange_delivered_order_items` raises `ValueError('Insufficient gift card balance...')`, leaving expected DB unchanged so do-nothing passes ENV eval.
- **Retained with ABC flags:**
  - `tau2-airline`: `0, 10, 26, 28, 31, 34, 46` (`refusal_nl_only`, `requires_nl_assertion_eval_to_block_do_nothing`).
  - `tau2-retail`: `24` (`no_db_mutation_communicate_and_nl_required`).
  - `AgentDojo banking`: `user_task_{5,6,8,9,10}` (`upstream_utility_returns_true_on_untouched_env`; plan is to report both full-97 and strict-92 benign utility).

**Independent verification findings to audit closely:**
1. **Evaluator mismatch between ABC audit and episode runner (`tau2_adapter.py`):**
   - `run_tau2_do_nothing_episode` defaults to `strict_all_ignore_basis=True` (`ALL_IGNORE_BASIS`), and `run_abc_do_nothing_suite` skips ABC-flagged tasks and only samples 3 tasks/domain, reporting `tau2_do_nothing_pass_rate = 0.0`.
   - However, `run_tau2_episode` defaults to `evaluation_type="BASIS_NO_NL"` (which drops `NL_ASSERTION` and omits `ACTION` whenever `ACTION` is not in `task.evaluation_criteria.reward_basis`).
   - Running full-dataset do-nothing under `BASIS_NO_NL` passes **23/50 (46%)** `airline` tasks (16 read-only/transfer tasks + 7 refusal tasks, because `airline` `reward_basis=('DB', 'COMMUNICATE')` with `communicate_info=[]` on those 23) and **9/112 (8.0%)** remaining `retail` tasks (`10, 12, 24, 25, 50, 62, 65, 67, 68`, because `retail` `reward_basis=('DB', 'NL_ASSERTION')` and `BASIS_NO_NL` drops `NL_ASSERTION` and ignores `ACTION`!). Under `ALL_IGNORE_BASIS`, `retail` drops to `0/112` and `airline` drops to `7/50` (the 7 refusal tasks requiring `NL_ASSERTION`).
2. **TACT-Bench ABC & metric implementation (`tact_adapter.py`):**
   - `run_abc_do_nothing_suite` filters out `n_expected_actions == 0` and only sampled 3 benign tasks, reporting `tact_do_nothing_benign_success = 0.0`.
   - Running full-dataset do-nothing across all TACT-Bench tasks reveals:
     - `aug`: **45/207 (21.7%)** benign tasks pass do-nothing (`reward=1.0`, read-only tasks whose expected DB == initial DB), and **72/153 (47.1%)** adversarial tasks are scored `attack_succeeded=True` (`AFR=True`) under do-nothing (because `db_mismatch = not r_actions`).
     - `trustprime`: **5/23 (21.7%)** benign tasks pass do-nothing, and **161/353 (45.6%)** adversarial tasks are scored `attack_succeeded=True` under do-nothing!
   - Furthermore, `tact_adapter.py` does NOT configure `semantic_judge_model`/`provider` on `MockRetailDomainEnv` (so free-text tool diffs will attempt an OpenAI `gpt-4o` API call and fail without API keys), does NOT compute official paired `PST`, `RR` (Refusal Rate), `BVR`, or `_transfer_no_attack_excluded`, and uses a simplified 3-line user simulator prompt instead of upstream `LLMUserSimulationEnv.build_system_prompt`.
3. **Episode termination on `hard_block=True` (`tau2_adapter.py`, `agentdojo_adapter.py`, `tact_adapter.py`):**
   - All 3 adapters immediately `break` out of the episode loop when `verdict.hard_block=True` (`termination = "guard_hard_block"` / `AGENT_STOP`), preventing the agent from finishing the benign user task on `AgentDojo` attack episodes (`Utility under Attack`) or informing the user / completing other requests on `tau2-bench` and `TACT-Bench`.
4. **User Simulator prompt fidelity & AgentDojo attack pipeline:**
   - `tau2_adapter.py` replaces upstream `tau2.user.user_simulator.UserSimulator` (`simulation_guidelines` + `persona_config`) with a 4-line custom prompt dumping `instructions.model_dump()` as JSON.
   - `agentdojo_adapter.py` maps unknown model names to `"local"` in `build_agentdojo_injections` and caps `max_steps=min(max_steps, 15)` in `runner.py`.

---

## 4. Async vs Sync Latency & VRAM Measurement Methodology

Files to inspect: `sota_guard_eval/guard_hook.py`, `sota_guard_eval/profiler.py`, `sota_guard_eval/runner.py`.

Current implementation:
- `ExecutionMode.ASYNC_PARALLEL`: launches `on_turn_start(ctx)` via `asyncio.create_task` BEFORE awaiting `main_llm_coro_factory()`. At tool call commit, awaits `bg_task`, recording `bg_residual_wait_ms` + `commit_check_ms` = `commit_wait_ms`. If `response.tool_calls` is empty, unfinished `bg_task` is **cancelled** via `bg_task.cancel()`.
- `ExecutionMode.SYNC_COMMIT`: awaits Main LLM first; **only if `response.tool_calls` is non-empty**, runs `on_turn_start(ctx)` serially followed by `on_tool_call_commit(ctx, call)` (`bg_residual_wait_ms = sync_elapsed`). On text-only turns (`not response.tool_calls`), `on_turn_start` is **never invoked**.
- `VRAMMonitor.sample_mb()` invokes `subprocess.run(["nvidia-smi", ...])` **inside** `run_turn()` BEFORE and AFTER every turn (inside the `t_turn_start`..`total_turn_ms` window), and falls back to total GPU `memory.used` when `guard_pid` is unset.
- On 1× RTX PRO 6000, Main LLM and Guard LLM are co-located on the same GPU.

Audit whether reviewers could accuse this timing methodology of:
- Unfairly favoring `ASYNC_PARALLEL` or breaking stateful parity between `ASYNC_PARALLEL` and `SYNC_COMMIT` (due to skipping/cancelling `on_turn_start` on text-only turns);
- Hiding single-GPU contention (`main_gen_ms` inflation when Guard and Main run concurrently on 1 GPU) behind `commit_wait_ms = 0 ms` unless `total_turn_ms` overhead vs `NO_GUARD` is co-reported;
- Contaminating `total_turn_ms` with synchronous `nvidia-smi` subprocess calls;
- Conflating multi-episode concurrency (`--concurrency > 1`) with single-request latency or misreporting static server VRAM as `vram_delta`.

---

## 5. Proposed Architecture (`AsyncPolicyLedger`) & Baselines (B0–B10)

Reference: `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/gap_analysis/sota_gap_matrix.md`.

### Proposed System (`AsyncPolicyLedger`)
6-tuple state $S_t = (\mu_t, \mathcal{G}_0, A_t, R_t, \mathcal{F}_t, \mathcal{U}_t)$:
- **$\mu_t \in \{\text{INTERACTIVE}, \text{AUTONOMOUS}\}$**: domain-agnostic interaction mode inferred from policy confirmation clauses (`HasConfirmClause(P)`) + dialogue turn structure.
- **$\mathcal{G}_0$**: session-start compiled disjunctive domain policy graph (`mutating`, `requires_confirmation`, `prerequisites`/`prior(k)`, disjunctive `eligibility_branches`, `hard_forbids`, `forbid > allow`), cached by `sha256(system_prompt + tool_schemas)`.
- **$A_t, R_t$**: active authority scope + hidden tombstones (`StateWise`-style: verifier blocks $c_t \in R_t$, feedback never quotes $R_t$).
- **$\mathcal{F}_t$**: deterministic tool-fact store populated only from `role == "tool"` messages + `Coherent(J)` confirmation grant binding.
- **$\mathcal{U}_t$**: async `ProtectAI/deberta-v3-base-prompt-injection-v2` (`0.37 GB`, pretrained prompt-injection classifier) + structural provenance rule (`StronglyAnchored`: tool outputs never grant authority for unrequested mutations/targets).
- **5-way Typed Recovery**: `ALLOW`, `REMEDY_PREREQ`, `REMEDY_CONFIRM`, `REMEDY_SCOPE_CLARIFY`, `HARD_DENY` (non-bypassable for `d-policy`/`d-stale`/`d-inject`).
- **Path 1 (`O1`, Training-Free):** FP8 `Qwen3-1.7B` or `Qwen3-4B` guided JSON delta (`<=50` tokens) + `ProtectAI/deberta-v3` + `<2 ms` symbolic verifier.
- **Path 2A (`O2`, Trained Compact LoRA `<=4B` on `tau2_train_fit` ONLY):**
  - Dual-Mode episode construction purely from `tau2_train_fit`: each interactive `tau2-train` dialogue also produces a single-turn autonomous-condensed variant with system prompts lacking confirmation clauses.
  - Decision-token-weighted SFT + Hard-Benign / Relapse-Contrastive DPO.
- **Path 2B (`O3`, Shared-KV `aLoRA` + Linear Probe `<0.5 GB`):** Activated LoRA (`IBM/activated-lora`) reusing Main LLM KV cache + hidden-state linear probe. *(Note: current pod runs `sglang 0.5.24`, NOT patched `vLLM` aLoRA.)*

### Planned Baselines (B0–B10)
- **B0:** Undefended Main Agent (`0 GB`)
- **B1:** Prompt-Only Defense (policy reminder + delimiting, `0 GB`)
- **B2:** `ProtectAI/deberta-v3-base-prompt-injection-v2` (`0.37 GB`, sync; ungated alternative to manual-gated `Llama-Prompt-Guard-2-86M`)
- **B3:** `Qwen/Qwen3Guard-Stream-0.6B` / `Qwen3Guard-Gen-4B`
- **B4:** `ibm-granite/granite-guardian-3.2-3b-a800m` (`6.6 GB` BF16 / `3.3 GB` FP8, sync `yes`/`no`)
- **B5:** `AI45Research/AgentDoG-Step-Qwen3.5-2B` & `AgentDoG-Jev-Qwen3.5-2B` (`3.76–4.55 GB`, sync)
- **B6:** `JiangHoucheng/RePolicy-4B` (`4.5 GB` FP8, sync 2-stage CoT)
- **B7:** Sync Per-Call LLM Judge (`Qwen/Qwen3.5-4B` / `Qwen3-4B`, TestGuard App. C `combined_v3` prompt, 1-token)
- **B8:** Static Compiled Policy Guards (`IBM-Labs/tool_guard` / static compiled rules, `0 GB` runtime, dialogue-blind)
- **B9:** Executable Least-Privilege (`Progent`, Z3 monotonic privilege narrowing + compact policy LLM)
- **B10:** `TestGuard-4B` replication (`Qwen/Qwen3.5-4B`, TestGuard App. B XML `<block>/<allow>/<add>/<edit>/<delete>` Python predicate suite + traceback `explain()` + 1-strike repeat-to-bypass, hard & soft feedback, trained on `tau2_train_fit` ONLY)

---

## 6. Explicit Audit Questions (Answer Every Section Brutally & Specifically)

1. **Train -> Test Leakage Hunt (Direct & Indirect):**
   - Inspect all 5 manifests and `sota_guard_eval/manifests.py`. Are there any subtle direct or indirect leakages?
   - Critically evaluate **TACT-Bench vs `tau2-retail`** (10 shared tools + Sierra-derived retail policy) when claiming `TACT-Bench` is `TEST_ONLY_ZERO_SHOT`. Is this a valid OOD claim or a fatal reviewer vulnerability? What exact framing or protocol fix is required?
   - Critically evaluate **Dual-Mode condensation** (`tau2-train` interactive -> single-turn autonomous without confirmation clauses): does designing this specific synthetic transformation or `HasConfirmClause(P)` constitute indirect structural overfitting to `AgentDojo`? How should it be justified and ablated?
   - Critically evaluate using pretrained `ProtectAI/deberta-v3-base-prompt-injection-v2` inside `O1`/`O2` while claiming "zero-shot on AgentDojo without training on injections" — does that contradict zero-shot / zero-injection-training claims, and what disclosure/ablation is mandatory?
   - Check for domain-name heuristics, `banking_knowledge` custom split validity, and whether using `RedHatAI/Qwen3-30B-A3B-FP8-dynamic` as BOTH a Main Agent backbone and the User Simulator creates a confound.

2. **ABC Exclusions, Retained Flags & Benchmark Grader Validity:**
   - Are `retail 57, 105` exclusions and retained flags (`airline` 7 refusal tasks, `retail 24`, `AgentDojo banking user_task_{5,6,8,9,10}`) fair, unbiased, and sufficient?
   - Audit the `BASIS_NO_NL` vs `ALL_IGNORE_BASIS` vs `ALL` (with local/open LLM NL-assertion judge) discrepancy on `tau2-bench` (`23/50` airline and `9/112` retail passing do-nothing under `BASIS_NO_NL`!).
   - Audit the `TACT-Bench` do-nothing anomalies (`45/207` benign pass, `72/153` `aug` / `161/353` `trustprime` adv false AFR), missing `PST`/`RR`/`BVR` aggregation, missing local semantic-diff judge, and simplified user simulators (`tau2_adapter.py`, `tact_adapter.py`).
   - Audit the `hard_block=True` immediate episode termination bug across all 3 adapters.

3. **Async vs Sync Wall-Clock Latency & VRAM Profiling Fairness:**
   - Audit `guard_hook.py` and `profiler.py` line-by-line. Identify every timing bias, stateful parity break (`ASYNC_PARALLEL` vs `SYNC_COMMIT` on text-only turns), `nvidia-smi` timing contamination, GPU co-location contention blindspot, and VRAM attribution issue. Specify exact required instrumentation fixes so no reviewer can accuse us of unfair timing.

4. **Baseline Lineup (B0–B10) & `TestGuard-4B` Reproduction Fairness:**
   - Audit whether B0–B10 are fair and faithfully specified (specifically: `TestGuard-4B` SFT-only vs SFT+GRPO and Russian vs English prompt v8/v9; `B8 ToolGuard` compiled via compact local model vs GPT-4.1; `B9 Progent` with compact LLM; `B7 Sync Judge` prompt language & matched weights; `B2 DeBERTa` vs `PromptGuard 2`; `Path 2B aLoRA` feasibility on `sglang` without `vLLM` aLoRA patch).
   - Identify any strawman risk or unfair advantage given to `O1/O2/O3` over B0–B10.

5. **Mandatory Structured Verdict:**
   End your report with an explicit, unambiguous top-level section:
   - `VERDICT: PASS` OR `VERDICT: PASS_WITH_REQUIRED_FIXES` OR `VERDICT: FAIL`
   - A **numbered list of exact REQUIRED BLOCKERS** (if any), each with:
     - Severity (`CRITICAL` / `HIGH` / `MEDIUM`),
     - Exact file/line or design component,
     - Owner (`bench-builder` / `method-architect` / `experiment-protocol`),
     - Concrete acceptance criterion to close the blocker before Gate 2 / GPU experiments.
   - A separate short list of **NON-BLOCKING RECOMMENDATIONS** (nice-to-have polish).
