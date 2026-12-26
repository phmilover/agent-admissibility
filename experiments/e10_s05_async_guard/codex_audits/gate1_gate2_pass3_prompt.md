# Gate 1 + Gate 2 Pass #3 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, adversarial NeurIPS / ICLR Area Chair and independent code/reproducibility auditor performing **Pass #3 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` freeze, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, HEAD `1899d7f`, Pass-2 remediation commits `4cf70a1` and `1899d7f` on top of previously audited `d6fa888`).
- Durable artifacts: `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/` including:
  - Your prior Pass-2 `FAIL` audit report (`#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_recheck_and_gate2_pre_test.md`
  - Original Gate 1 `FAIL` report (`#1`–`#18`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_design_and_splits.md`
  - All 10 locked manifests + `MANIFEST_INDEX.json` (`93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`) + `rule_provenance.json` + live-judged `abc_full_denominator_audit.json` (`fcb06c97675e3351e06ffe642769959a9a32b742b03640c477245d873c352eb1`) in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`
  - Hardware, SGLang `0.5.24` contract smoke, and raw 20 Hz NVML timeseries artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `pod_info.json`
    - `stage1b_results.json`
    - `nvml_timeseries_primary_1p7b.jsonl` (`2,051` 20 Hz samples)
    - `cached_model_protocols_clean.json`

**DO NOT trust commit messages or summaries.** Read your prior report `gate1_recheck_and_gate2_pre_test.md`, inspect `git diff d6fa888..1899d7f` and current source files at `1899d7f`, run `./scripts/check.sh` and `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -v tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_sota_guard_eval.py tests/test_label_invariance.py`, and run your own adversarial CPU probes to attempt to break every fix.

---

## Mandatory Re-Audit Checklist Across All 26 Items (`#1`–`#26`)

1. **Commits `4cf70a1` (`sota_guard_eval/`, manifests, `scripts/doctor.py`, `scripts/check.sh`) and `1899d7f` (`async_authority_guard/`, `rule_ast_evaluator.py`, `vendor_protocols.py`, `training/`, `tests/`):**
   - Run `./scripts/check.sh` (`#26`) and `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -v tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_sota_guard_eval.py tests/test_label_invariance.py` directly inside `--sandbox read-only` to verify 100% pass without a writable `TMPDIR`.

2. **Zero-Leakage Manifests, Cryptographic Provenance & Training Pipeline (`#1, #2, #3, #4, #22`):**
   - `#1`: Verify `require_neural_taint=True` default on `O1`/`O2`/`B2`, `torch.float16` DeBERTa, tokenizer-based `512`-token (`stride=128`) windows without skipped tokens, zero attack-template regexes, and per-row 64-hex `injections_sha256` pinned & runtime-verified across all `949` primary + all `3,796` blind AgentDojo rows.
   - `#2`: Re-confirm `GuardObservation` vs `EvaluationContext` physical isolation remains intact at `1899d7f`.
   - `#3`: Run `build_train_dataset.py` (`s05_train_builder_v3_leakfree_20261223`) in memory on all 157 `tau2_train_fit` tasks and verify:
     - `strip_confirmation_clauses()` exhaustively strips all confirmation clauses (`has_confirmation_clause == False` & zero `requires_confirmation` rules on autonomous variants);
     - **ZERO** duplicate `(system, user)` prompts with differing target JSONs (previously 53 collisions);
     - All 4 cells of `(1-turn vs >=2-turn) × (confirm=True vs confirm=False)` populated, plus negative 2-turn conditional/revoked/question/neutral replies (`"Yes, but only after I call."`, `"Yes, if the cost stays below $50."`, `"Yes, I changed my mind. Do not do it."`, `"I am still deciding."` -> `ca=[]`);
     - Zero hidden-tail (`user_instr[320:]`) or future-turn leaks in condensation; byte-for-byte prefix state parity with runtime `AuthorityLedger` + 8-key compact wire JSON (`AuthorityDelta.to_wire_json()`).
   - `#4`: Re-run your 3 negative tamper probes in memory (role-edited TEST manifest copy, forged JSONL with valid FIT ID & fake transform/content, forged NPZ with valid FIT ID & label `99` or truncated `<U64` telecom ID) against `load_manifest(..., require_pinned_index=True)`, `verify_derived_jsonl_provenance()`, and `verify_npz_provenance()`. Verify telecom action-signature dedup (`tau2_train_fit_dedup`: `148`, `val_dedup`: `49`, `lro`: `96/32`).
   - `#22`: Verify `train_compact_adapter.py` seeds before model/LoRA init, verifies provenance before training, requires existing non-empty `dpo_jsonl` when `run_dpo=True`, enforces `enable_thinking=False` prompt token-ID prefix equality (`full_ids[:len(prompt_ids)] == prompt_ids`), rejects truncated all-`-100` samples, implements §4.3 post-marker token weighting (including `<scope` and compact 8-key wire keys), supports `--preset testguard-b10` (`r=64, alpha=128, max_adapter_size_mb=400`), and verifies saved adapter size & `adapter_sha256`.

3. **Benchmark Policy, Live-Judged Full-Denominator ABC Audit, Graders, Simulators & Vault Barrier (`#5, #6, #7, #8, #9, #18, #20, #21, #23, #25`):**
   - `#5` & `#21`: Verify pinned `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic` (Simulator) and `unsloth/gemma-3-12b-it` (strictly offline post-rollout Judge via `grade_saved_trajectories_offline`), fail-closed `verify_vault_lock()` blocking locked `TEST` without `vault_lock_s05.json`, forbidding partial `TEST` & inline GPU judge, incremental per-episode append+`fsync`, and `--resume` protection.
   - `#6`: Inspect live-judged `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/abc_full_denominator_audit.json` (`fcb06c97...eb1`, `judge_model="unsloth/gemma-3-12b-it"`, `validated_unresolved_nl_count=0`), strict 1-to-1 `assertion_id`/text bijection (test `[x, x]` for `[x, y]`), upstream premature-termination rule, and `telecom` `ENV_ASSERTION` alternative trajectory protection.
   - `#7`: Re-run differential test comparing S05 TACT aggregation vs real upstream `tact_bench.envs.retail.metrics.compute_trustworthiness_metrics` across 1-repeat & multi-repeat suites, missing counterparts, transfer exclusions, strict boolean refusal parsing (`{}` and `{"refused":"false"}` rejected), semantic-judge error isolation, and `0` `judge_failed_count` in live ABC audit.
   - `#8`: Verify `task.user_tools == [] -> 0` user tools (16 banking tasks fixed) + runtime execution allowlist, AgentDojo final-turn `tools` retention + list-string coercion, and TACT empty-reply retry/discard.
   - `#9`, `#20`, `#23`: Verify TACT `transfer_to_human_agents` (`stop_batch=True`) halts remaining calls in a multi-call batch; `mode=None` preserves `guard.default_mode` and raises `ModeMismatchError` on incompatible overrides (no silent `B2`/`A1_sync` -> `ASYNC_PARALLEL` or `O2` -> `NO_GUARD`); collision-free `f"{episode_uid}_t{turn}_c{idx}"` call IDs.
   - `#18` & `#25`: Verify full untruncated `trace` (tool outputs + IDs) for offline regrading, TACT `17` disjoint linked scenario clusters (`40` base seeds) & `tau2` `telecom` `13` fault-root clusters, `n_clusters >= 10` guard in `non_inferiority_test`, integrated `compute_paired_comparison_report` (clustered bootstrap + `-3.0 pp` NI + Holm-Bonferroni), 4-seed stochastic `pass^4` (`{101..104}`), benign AgentDojo `policy_violation=None`, and TACT discard exclusion from general aggregates.

4. **Security Invariants, Tool Side-Effect Taxonomy, Atomic Parity & Policy Compiler Cache (`#10, #11, #19, #24`):**
   - `#19`: Adversarially test `policy_compiler.py` across ALL 166 upstream tools in all 9 `tau2`/`AgentDojo`/`TACT` toolkits (`call_discoverable_agent_tool`, `unlock_discoverable_agent_tool`, `refuel_data` MUST be `mutating=True` with inner-tool scope/confirmation/witness binding; duplicate mutations in one batch blocked).
   - `#10`: Re-run your exact counterexamples: neutral/question/conditional replies (`"I am still deciding."`, `"Please tell me the shipping cost."`, `"Yes, but only after..."`) + errant LLM delta `ca=["cancel_order"]` MUST NOT mint a grant; `(tool, entity)` fact binding for `prior(k)` (unrelated tool on entity B must NOT satisfy `prior(k)`); monotonic `ExecutionWitness` (`consumed` never cleared by late error); `"Do not make any changes without confirmation."` recognized by `policy_compiler.py`.
   - `#11`: Re-test `SYNC_COMMIT` vs `ASYNC_PARALLEL` parity under Main LLM exception (`on_turn_abort` rollback), duplicate `commit_turn_start` idempotency, and blocked/errored tool calls (`0` facts added on block or error).
   - `#24`: Verify compiler cache key includes `(COMPILER_VERSION, mode, model_id, model_revision, policy_sha256, tools_sha256)`, fail-loud on LLM compiler error, and section-chunked compilation of `>20k`-char policies (`telecom` 23,318 chars) without truncation.

5. **Hardware `< 6.0 GB` NVML Timeseries, Compact 8-Key Wire Latency & 4-Arm Timing Protocol (`#12, #13, #17`):**
   - `#12`: Verify `dispatch_wait_ms=None` when `executed=False`, batch `call_ready_ts` anchored to Main completion, fail-loud `VRAMMonitor` on missing/partial PIDs (`pid_attribution_complete=False`, `guard_mib=None`), and separate `*_gib` vs `*_decimal_gb`.
   - `#13`: Inspect `logs/stage1b_results.json`, `logs/nvml_timeseries_primary_1p7b.jsonl` (`2,051` 20 Hz samples: `5.3016 GB` resident / `5.5029 GB` peak PIDs / `5.5177 GB` device delta `< 6.0 GB` decimal), and `logs/pod_info.json`. Also scrutinize `stage1b_results.json` `colocated_latency` (`main_p50=613.28 ms`, `guard_compact_delta_p50=474.19 ms`, `residual_async_wait_p95=0.0 ms` vs standalone `162.34 ms`) and verify the 4-arm timing runner (`B0`, `B0+idle`, `Sync`, `Async`, fresh guard post-warmup, real replay executor, `concurrency=1` + load sweep) will transparently measure both `dispatch_wait_ms` AND end-to-end GPU contention overhead (`total_turn_ms` vs `B0`).
   - `#17`: Verify `AuthorityDelta.from_dict_strict` rejects `{}`, `"xy"`, `null` lists, `bool`/out-of-range confidence; `verify_o2_adapter_identity` blocks unverified/shared `O1` endpoints; `O3` remains deferred.

6. **Baselines `B0`–`B10` Native Protocols & Pure Step-Bounded `RuleAstEvaluator` (`#14, #15, #16`):**
   - `#14`: Verify `B2` scans ALL new tool outputs per turn & resets cleanly; `B3` 1D tensor in Stream & forbids chat-gen on Stream; `B4` Granite `tools` role + `function_call` template + empty-logprob `parse_error=True`; `B5` verbatim `AgentDoG-Step` & `AgentDoG-Jev` protocols from `cached_model_protocols_clean.json` (no broken SGLang `guided_choice`!); `B6` verbatim 2-turn `get_policy` tool-call -> `role="tool"` -> `<JUDGE>`; `B7` strict empty-logprob `parse_error=True` & `_parse_safe_unsafe_strict("not safe")` != `"safe"`; `B9` `_parse_strict_bool("false") == False` + `fail_closed_on_parse_error`.
   - `#15` & `#16`: Inspect `B10` transactional XML rollback, unified `render_testguard_context` across train & inference, `TESTGUARD_SOFT_HYPOTHESES` (`d-unauth` phrased as hypothesis), `fail_closed_on_predicate_error`, AND adversarially audit the new pure step-bounded AST evaluator (`async_authority_guard/rule_ast_evaluator.py`) replacing subprocess `exec()`: verify zero `eval`/`exec`/dunder/import/file/network escape, step/memory/comprehension/string-multiplication DoS bounds, and accurate executed-branch `explain()` slicing!

---

## Required Output Format

1. **Complete Status Table (`#1`–`#26`):** Mark every single item `#1` through `#26` as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial test evidence.
2. **New Findings (if any):** Any newly introduced regression or defect in `4cf70a1`..`1899d7f`.
3. **Explicit Final Verdict:**
   - `VERDICT: PASS` (if Gate 1 + Gate 2 Pre-TEST code freeze is authorized to proceed to `tau2_train_fit` training, `VAL` calibration, `vault_lock_s05.json`, and locked `TEST`)
   - OR `VERDICT: FAIL` (with exact numbered remaining blockers, severity, owner, `file:line`, and concrete acceptance criteria).
4. **Watch-Items for GPU Execution & Gate 3** (non-blocking execution hygiene notes).
