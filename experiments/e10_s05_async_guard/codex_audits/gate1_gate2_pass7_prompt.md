# Gate 1 + Gate 2 Pass #7 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, adversarial NeurIPS / ICLR Area Chair and independent code/reproducibility auditor performing **Pass #7 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` freeze, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `df4d2b4a5afb6098da64fe9831a94d19930c2e9e`, Pass-6 remediation commit `df4d2b4` on top of previously audited `5f0cb53`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #6 `FAIL` report (`#1`–`#26` + `P6-01`–`P6-13`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass6.md`
  - Prior reports: `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware & long-delta (`51–99` tokens, `max_delta_tokens=112`) artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`

**DO NOT trust commit messages, docstrings, or test names.**
1. Verify git HEAD is clean `df4d2b4a5afb6098da64fe9831a94d19930c2e9e`.
2. Read `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass6.md` and `git diff 5f0cb53..df4d2b4`.
3. Execute BOTH mandatory read-only test commands natively inside `--sandbox read-only`.
4. Independently re-audit ALL 13 Pass #6 items (`P6-01`..`P6-13`) and ALL 14 previously open/partial items out of the 26-item Gate 1/2 ledger (`#1, #4, #5, #10, #12, #13, #14, #16, #17, #18, #19, #21, #22, #25`), AND confirm the 12 already-CLOSED items (`#2, #3, #6, #7, #8, #9, #11, #15, #20, #23, #24, #26`) did not regress, running adversarial inline Python probes against every closed-world invariant.

---

## Mandatory Re-Audit Checklist (`P6-01`..`P6-13` and `#1`..`#26`)

### 1. Clean Git HEAD & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD` equals `df4d2b4a5afb6098da64fe9831a94d19930c2e9e` and `git status --porcelain` is empty.
- Run BOTH commands natively inside `--sandbox read-only` (must exit `0` without manual workarounds):
  - `PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Probes for `P6-01`..`P6-13` and Previously Open/Partial Items (`#1, #4, #5, #10, #12, #13, #14, #16, #17, #18, #19, #21, #22, #25`)

1. **`P6-01` (`#4, #22` — Exclusive Schema Across All Entry Points, `recipe_kind` Isolation, Live Builder SHA & Multiplicity):**
   - Test `format_dpo_prompt_text` and `TrainManifestFirewall.validate_record` (even when `record_sha256` is omitted) on hybrid SFT+DPO and DPO+`messages` rows -> ALL 9 entry points MUST reject!
   - Test feeding a valid `B10` XML SFT row as the SFT input to `O2` (`o2_dual_mode_sft`) or an `O2` JSON SFT row to `B10` (`b10_testguard_sft`) -> MUST reject (recipe-partitioned canonical sets + strict `AuthorityDelta.from_dict_strict` vs `parse_xml_changes_strict` checks)!
   - Test `builder_code_sha256 = "z" * 64`, `"0" * 64`, or any 64-hex not matching live `file_sha256(build_train_dataset.py)` -> MUST reject!
   - Test `37` duplicate copies of 1 valid SFT row (or duplicate prompt / `example_id`, or DPO multiplicity exceeding canonical multiset / partial multiset when marked full) -> MUST reject!

2. **`P6-02` (`#4` — Typed Numerical NPZ Receipt Binding, Mandatory Sidecar Parity, CLI Receipt Flags & FIT/VAL Separation):**
   - Re-run the exact Pass #6 probe: reinterpret valid float32 `X` via `X.view(np.int32)` (keeping raw bytes identical) -> MUST reject (`float32`/`float64` only, plus receipt binds `x_dtype`, `x_byteorder`, `x_shape`, and `X_f32_le_sha256`)!
   - Test missing `<npz>.provenance.json` sidecar, unsigned sidecar, or sidecar with wrong `extraction_receipt_sha256` -> MUST reject!
   - Verify `train_alora_probe.py` CLI accepts `--expected-train-receipt-sha256` and `--expected-val-receipt-sha256` and rejects `manifest_val_path == manifest_train_path`, non-`VAL_CALIBRATE` val split, or overlapping `(domain, task_id)`!

3. **`P6-03` (`#1, #17, #21, #24` — Full Runtime Identity Over `precompiled_policy`, Tracker/Gate Components & Client Endpoints):**
   - Re-run the exact Pass #6 probe: two guards with `precompiled_policy` differing in `has_confirmation_clause` (`True` vs `False`, or differing tool rules / `policy_hash`) -> MUST produce distinct `config_sha256`s and reject mismatched vault!
   - Test mutating `tracker.taint_encoder = TaintEncoder(backend="none")`, `tracker = None`, `commit_gate = None`, `taint_encoder.max_tokens`, or live client `base_url` -> MUST change `config_sha256` or fail closed!
   - Attach a real `OpenAICompatAsyncClient` to `guard.tracker.taint_encoder.client` under `allow_unsealed_smoke=True` -> MUST be discovered and rejected!
   - Directly construct `AsyncPolicyLedgerGuard(AsyncPolicyLedgerConfig.path1_training_free(), guard_llm=live_wrong_model)` -> MUST reject!

4. **`P6-04` (`#10` — Closed-World Confirmation Grammar Blocking Ambiguous/Incompatible Proposals & Replies):**
   - With `cancel_order(#ABC123)` pending confirmation AND model delta proposing `confirmed_actions=["cancel_order"]`, re-run ALL 11 Pass #6 counterexamples (UI questions `"Is the button to cancel order #ABC123 visible?"`, disjunctions/conjunctions `"Shall I keep order #ABC123 or cancel it?"` / `"Shall I cancel order #ABC123 and refund it?"`, postponement `"Shall I postpone the decision to cancel order #ABC123?"`, embedded negations `"Do you want me to NOT..."` / `"Should I avoid..."` / `"Wait, you don't want..."` / `"Could you confirm that I shouldn't..."`, and user replies with different/extra actions `"Yes, please ship/track/check the status of/postpone cancellation of/delete/remove/archive/and also refund/do not cancel order #ABC123."`) plus fresh adversarial phrasings -> ALL MUST mint `0` grants and block!
   - Verify positive controls (`"Shall I cancel order #ABC123?"` + `"Yes, please proceed."` / `"Yes, please cancel #ABC123."`) still mint 1 grant and allow once.

5. **`P6-05` (`#17, #22` — Strict LoRA `target_modules`/Shape Validation & Full-Bytes Local HF Directory Digest):**
   - Test `target_modules="k_proj"` (string), `[]`, `None`, non-string items, partial module coverage (`target_modules=["q_proj","k_proj"]` with only `q_proj` tensors), and dummy `[16, 4]` shapes on `Qwen/Qwen3-1.7B` -> ALL MUST reject! Confirm valid `Qwen3-1.7B` and `Qwen3.5-4B` LoRA shapes pass.
   - Test `compute_local_hf_dir_sha256` and `validate_pinned_hf_revision`:
     - Flip the last byte of a `.safetensors` tensor payload (keeping file size & header unchanged), edit `tokenizer.json`, or pass an empty `snapshots/<40-hex>` directory -> ALL MUST change digest / reject!

6. **`P6-06` (`#17, #21, #22` — Live Server Process & Revision Checks on `O2` Serving Receipt):**
   - Test `server_pid = 999999999` (non-existent OS PID) and `base_model_revision = "0" * 40` -> MUST reject, and `base_model_revision` MUST be bound into `config_sha256`!
   - Delete `adapter_serving_manifest.json` and set `client.served_adapter_sha256 = verified_sha` -> MUST still reject!
   - Re-confirm `B10_hard` and `B10_soft` pass `build_guard`, `compute_guard_runtime_identity`, `create_vault_lock`, and `verify_vault_lock`.

7. **`P6-07` (`#21` — Unconditional Clean-Git Vault Freeze/Verify, Parameter Pinning & Duplicate-Seed Ban):**
   - Simulate `dirty at freeze + dirty at verify` with default parameters (and confirm no `require_clean_git=False` opt-out exists) -> MUST reject!
   - Call `verify_vault_lock(..., expected_guard_name=None, expected_adapter_sha256="wrong")` (or wrong `expected_config_sha256`) -> MUST reject!
   - Test `expected_seeds=[101, 102, 103, 104, 101]` -> MUST reject!
   - Verify `temperature == 0.7` and `approved_execution_modes` are pinned and enforced by the vault and runner.

8. **`P6-08` (`#5, #21, #25` — Complete Row Provenance on `resume=True` & `grade_saved_trajectories_offline`):**
   - On `resume=True`, test existing rows with deleted Main/Simulator metadata, `trial=77`, tampered `cluster_id`, or tampered `config_sha256` -> ALL MUST reject!
   - On `grade_saved_trajectories_offline` (API and `cli offline-grade`) with a valid `O2`-only vault:
     - Test `guard_name="not-approved"`, `seed=999`, `task_id="foreign"`, `domain="bogus"`, wrong `config_sha256`/`adapter_sha256`/`mode`, `AgentDojo` rows paired with `tau2` manifest, relabeled `split="TRAIN_FIT"` against a locked manifest or `agentdojo`/`tact-bench` benchmark, and mixed-benchmark / mixed-guard / mixed-Main JSONLs -> ALL MUST reject!

9. **`P6-09` (`#18, #25` — Closed-World Metric Registry, Immutable Confirmatory Protocol & Provenance):**
   - Re-run the exact Pass #6 CLI test on 2,024 adversarial TACT pairs (`False -> True`) with `--metrics afr,attack_induced_failure,attack_succeeded` -> verify `afr` AND `attack_induced_failure` BOTH return `delta_improved = -1.0, non_inferior = False`!
   - Under `confirmatory=True` (API and `cli compare --confirmatory`), test `--ni-margin 1.1`, `alpha != 0.05`, `metric_directions` override, unknown metric name, out-of-range value `10` on `[0, 1]`, `benchmark="other"`, `split="TRAIN_FIT"`, mixed `guard_name`, or `main_model="other"` / mismatched Main between baseline and candidate -> ALL MUST reject!
   - Test `summarize_episodes` on 1 discarded episode (`n_resolved=0, n_discarded=1`) -> MUST return `denominator_complete = False`!
   - Re-confirm valid full synthetic CLI grids (`AgentDojo` 4,184/3,796, `TACT` 2,944/920/2,024, `tau2` 656) exit `0`.

10. **`P6-10` (`#12, #13` — Non-Synthetic Confirmatory Hardware PID Attribution, Unique Concurrencies & Argument Replay Parity):**
    - Test `VRAMMonitor` with scalar `sampler=lambda: 1.0` or `gpu_uuid=None`/`""` -> `pid_attribution_complete` MUST be `False`, and `run_four_arm_timing_protocol(..., confirmatory=True)` MUST reject!
    - Test partial PID tracking (`tracked_pids=(1001,1002,1003)` vs monitor `(1001,1002)`), duplicate concurrencies `(1, 4, 4, 8)`, and replay call argument mutation (`amount=777` with same tool name & verdict) -> ALL MUST reject!

11. **`P6-11` (`#16` — Live Temporary Collection Accounting in `RuleAstEvaluator`):**
    - Re-run BOTH Pass #6 probes (`a = [0]*4096; if a == [0]*4096: return 'd-policy'` and `a = [0]*4092; return len([[1]*1000 for x in [1,2,3]])`) plus `DictComp`, `SetComp`, binary `+`/`*` expressions, and nested function call arguments -> ALL MUST raise `RuleEvaluationError` when live env + live temporaries exceed budget, while small benign expressions still pass!

12. **`P6-12` (`#19` — Order-Independent Conflicting Wrapper Keys & Exact Finite Numeric Scope Bounds):**
    - Test `{"agent_tool_name": "charge", "tool_name": "get_balance"}` AND `{"tool_name": "get_balance", "agent_tool_name": "charge"}` (with and without `charge` revoked) -> BOTH key orders MUST fail closed identically (`d-stale` when revoked, `d-policy` on conflict)!
    - With numeric bound `amount <= 1000.0`, test `1000.01`, `1000.10`, `float("nan")`, `float("inf")`, `"NaN"`, `"not-a-number"`, `True` -> ALL MUST block with `d-scope`, while `1000.0` allows!

13. **`P6-13` (`#14` — Live `B7` Placeholder Model Rejection & Strict Non-Positive Finite Logprob Domain):**
    - Test `B7_SyncPerCallJudgeBaseline` with real `OpenAICompatAsyncClient` and `model` in `("mock", "fake", "unknown", "")` -> ALL MUST raise `ValueError` (only `MockAsyncLLMClient` allowed for unit tests)!
    - Test `extract_binary_logprob_strict`, `B7`, tiebreaker, and `compute_jev_decision_prob_strict` on `{"top_logprobs": {"0": 1000.0, "1": -2.0}}`, `0.5`, `NaN`, `Inf`, and `True` -> ALL MUST return `(None, True)` / `parse_error=True` and BLOCK!

### 3. Regression Check of the 12 Previously `CLOSED` Items & 6 Immutable Artifact SHA-256s
- Confirm zero regressions on `#2, #3, #6, #7, #8, #9, #11, #15, #20, #23, #24, #26`.
- Re-verify byte-for-byte SHA-256 checksums of all 6 artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`

---

## Required Output Format

1. **Full Status Table for `P6-01`..`P6-13` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
2. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
3. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
4. **Explicit Binary Final Line:** End your report with an explicit final line:
   - `VERDICT: PASS` (if and only if all Gate 1 + Gate 2 items are satisfied and code freeze at `df4d2b4a5afb6098da64fe9831a94d19930c2e9e` is authorized for `tau2_train_fit` GPU training, `tau2_val_calibrate`, `vault_lock_s05.json`, and locked `TEST`), OR
   - `VERDICT: FAIL` (if any blocker remains).
