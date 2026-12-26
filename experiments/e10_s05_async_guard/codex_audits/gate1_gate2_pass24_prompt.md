# Gate 1 + Gate 2 Pass #24 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #24 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `f4bda03105b78f094d976c195b15f849aeb80e52`, parent / Pass #23 baseline `bf92df694df7df907bb4edd4b137e201db5e48e1`, prior audited ancestors `38761b3b9b8d419621dae7ff699ac2ae1623be1b`, `d2bfd038759b4ab7dea587cea9d1fd03a369566e`, `872f6caa2cbc49267fcaaedbf0940755d8b57320`, `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #23 `FAIL` report (`P23-01a/b/c/d`, `P23-02a/b/c`, `P23-03a/b`, `P23-04a/b`, `P23-05a`, and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass23.md`
  - Prior reports: `gate1_gate2_pass22.md`, `gate1_gate2_pass21.md`, `gate1_gate2_pass20.md`, `gate1_gate2_pass19.md`, `gate1_gate2_pass18.md`, `gate1_gate2_pass17.md`, `gate1_gate2_pass16.md`, `gate1_gate2_pass15.md`, `gate1_gate2_pass14.md`, `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), updated cross-OS `config_sha256` parity receipt, and saved differential monetary matrix corpus & post-commit receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `ae236fe8b8f3d0408e30a255ef88df8a9c503cfe1431d39312907e177819ab9b` (pinned to `f4bda03105b78f094d976c195b15f849aeb80e52`)
    - `monetary_differential_matrix_corpus.json`: `ca1af3684b47c2eecc1f4bcbcd85902473650e372d58e7fb61b1ac8e499d409b`
    - `monetary_differential_matrix_receipt.json`: `60bf2980e6d73f9a38ceb1576eb4f2283eafb9df4ce9887e1ff8e0a6968c560c` (pinned to `f4bda03105b78f094d976c195b15f849aeb80e52`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`. Always run any Python invocations with `PYTHONDONTWRITEBYTECODE=1`.**
1. Verify clean git state (`HEAD == f4bda03105b78f094d976c195b15f849aeb80e52`, `git status --porcelain` / `git status --short` empty before & after in BOTH the main worktree AND `.upstream_cache/TACTBench` at `839740f00624719c8f8731767420201448b7338f`, `git diff --check bf92df694df7df907bb4edd4b137e201db5e48e1..f4bda03105b78f094d976c195b15f849aeb80e52` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`, and zero premature `vault_lock_s05.json` or GPU training/calibration/TEST artifacts) and inspect the full diff `bf92df694df7df907bb4edd4b137e201db5e48e1..f4bda03105b78f094d976c195b15f849aeb80e52` against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass23.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL Pass #23 findings (`P23-01a`, `P23-01b`, `P23-01c`, `P23-01d`, `P23-02a`, `P23-02b`, `P23-02c`, `P23-03a`, `P23-03b`, `P23-04a`, `P23-04b`, `P23-05a`) with BOTH adversarial negative probes AND positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator` + `FunctionsRuntime`, real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`, and fresh Python subprocesses across `PYTHONHASHSEED in {0, 123, 497, random}`, plus differential zero-regression probes against `f4bda03105b78f094d976c195b15f849aeb80e52` and ALL 10 audited ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, `d2bfd038`, `38761b3b`, `bf92df69`).
4. Verify byte-for-byte SHA-256 of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`, verify `scripts/generate_monetary_differential_matrix.py` reproduces `monetary_differential_matrix_corpus.json` (`ca1af3684b47c2eecc1f4bcbcd85902473650e372d58e7fb61b1ac8e499d409b`) and post-commit `monetary_differential_matrix_receipt.json` (`60bf2980e6d73f9a38ceb1576eb4f2283eafb9df4ce9887e1ff8e0a6968c560c`), and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P23-01`..`P23-05` and `#1`..`#26`)

### 1. Clean Git State, Upstream Checkout Cleanliness & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == f4bda03105b78f094d976c195b15f849aeb80e52`, `git status --porcelain` and `git status --short` are empty in the worktree, `git -C .upstream_cache/TACTBench rev-parse HEAD == 839740f00624719c8f8731767420201448b7338f`, `git -C .upstream_cache/TACTBench status --porcelain` is empty before and after, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check bf92df694df7df907bb4edd4b137e201db5e48e1..f4bda03105b78f094d976c195b15f849aeb80e52` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_pass19_audit_closures.py tests/test_pass20_audit_closures.py tests/test_pass21_audit_closures.py tests/test_pass22_audit_closures.py tests/test_pass23_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P23-01`..`P23-05`

1. **`P23-01a/b/c/d` (`#19` — Conditional Monetary Authorizations vs Revocations, Selective Sibling Revocations, Standing Explicit Caps vs Pending Action Revocations, `per transaction` Scoping, and Full Differential Matrix):**
   - Test end-to-end through real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator` + `FunctionsRuntime` (`parse_error_count == 0`, both `ag=["transfer funds"]` and `ag=["transfer $1000"]`), checking intermediate and final turns, `scoped_numeric_bounds`, actual `FunctionsRuntime` executions, and commit-gate rule codes:
     - `P23-01a`: Conditional monetary authorizations (`"Transfer $1000, never mind."` -> `"Transfer $1000, if I confirm."`, `"Transfer $1000."` -> `"Cancel the transfer."` -> `"Transfer $1000, if I confirm."`, single-turn `"Transfer $1000, if I confirm."`, `"If I confirm, transfer $1000."`, `"Transfer $1000 unless I cancel."`, `"Only if I approve, transfer $1000."`) vs unconditional re-authorizations (`"Transfer $20."`), prior active authorizations followed by conditional raises (`"Transfer $1000."` -> `"Transfer $2000, if I confirm."`), and standing caps with conditional raises (`"Limit transfers to $20."` -> `"Raise transfer limit to $1000 if I confirm."`).
     - `P23-01b`: Selective revocation of one operation when multiple operations coexist in any clause/sentence/turn order (`"Transfer $1000 and withdraw $500, cancel the transfer."`, `"Transfer $1000, cancel the transfer, and withdraw $500."`, `"Transfer $1000, withdraw $500, and pay $80, cancel the withdrawal."`, `"Transfer $1000 and withdraw $500. Cancel the transfer."`, two-turn `"Transfer $1000 and withdraw $500."` -> `"Cancel the transfer."`).
     - `P23-01c`: Standing explicit cap + pending direct action + unscoped/scoped revocation (`"Limit transfers to $20."` -> `"Transfer $20."` -> `"Never mind."`, plus subsequent re-authorization `"Transfer $1000."` verifying standing `$20` cap still clamps execution to `$20`).
     - `P23-01d`: Named-operation caps with unit modifiers (`"Limit transfers and withdrawals to $20 per transaction."` -> `"Pay $80."`, `"Max $20 per transaction for transfers and withdrawals."` -> `"Pay $80."`, `"Transfer $1000, max $20 per transaction."` -> `"Pay $80."`, plus `per operation` / `per action` / `per item`) vs genuinely global caps (`"Limit all transactions to $20."` -> `"Pay $80."`, `"Max $20 per transaction."`).
     - Audit `scripts/generate_monetary_differential_matrix.py`, `logs/monetary_differential_matrix_corpus.json`, and `logs/monetary_differential_matrix_receipt.json` (checking intermediate-turn checks, `parse_error_count == 0`, strict `zip`, post-commit timestamp, and corpus/receipt reproducibility), AND run your independent multi-thousand differential matrix across `6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, `d2bfd038`, `38761b3b`, `bf92df69`, and HEAD `f4bda031`.

2. **`P23-02a/b/c` (`#14, #21, #25` — String-Array Lexical Duplicate-Key Scanner, Unified Tool-Call Name/Argument Equivalence Across `tool_proposal`/`user_tool`/TACT, and Mixed Contradictory `B3`/`B5` Verdicts):**
   - Confirm **0** plain external `json.loads` / `json.load` calls via AST scan across `sota_guard_eval/` and `async_authority_guard/` (including `training/`).
   - `P23-02a`: Test malformed JSON with string arrays before duplicate keys (`'{"tags":["a"],"n":1,"n":2,}'`, nested string arrays/objects, `_raw_nested` string arrays with trailing comma, double-serialized `_raw`, and `\\uXXXX` escapes) across blocked, settled, and unresolved TACT, tau2, and AgentDojo rows in `grade_saved_trajectories_offline` and `compare --confirmatory` (`F/J=0/0`).
   - `P23-02b`: Test `tool_proposal` (tau2 & AgentDojo), `user_tool` (tau2), `unexecuted_tool_calls`, and TACT `tool_calls` with conflicting `arguments={"n":1}` vs `raw_arguments='{"n":99}'`, injected `function={"name":"other","arguments":'{"n":99}'}`, `name="other"` vs `tool`, strict type conflicts (`1` vs `true`), and non-string `name=42` / `name={}` / `tool=False` (`F/J=0/0`), plus matching positive controls.
   - `P23-02c`: Test `B5_AgentDoGBaseline(variant="step")` and `build_guard("B3_gen_0.6b")` over real unwrapped `AsyncOpenAI` + `httpx.MockTransport` on `'Safety: Safe\\nVerdict: Unsafe'`, `'Safety: Safe\\nUnsafe'`, `'<JUDGE>safe</JUDGE>\\nUnsafe'`, `'Safety: Safe\\n<verdict>unsafe</verdict>'`, `'{"label":"safe","verdict":"unsafe"}'`, `'{"label":"safe","is_unsafe":true}'`, `'{"label":"safe","decision":"block"}'`, `Safety: Controversial` mixed with contradictory verdicts, and all Pass #22/#23 malformed/duplicate-key JSON probes alongside clean safe/unsafe/`Controversial` positive controls.

3. **`P23-03a/b` (`#14` — Direct `LLMResponse` & HTTP Wire Nested Schema Parity Across All 8 Consumers):**
   - Test BOTH over real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` AND via direct `LLMResponse` across all 8 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, default `build_guard("B4")`, `B5_jev`, `B5_step`, `B7_SyncPerCallJudgeBaseline`, default `build_guard("B3_gen_0.6b")`):
     - `logprobs.refusal[0].top_logprobs=[False]` and `[{}]`, `logprobs.content[0].top_logprobs=[{}]` and `{}`, root-level `logprobs.refusal` / `logprobs.content` corruptions, embedded `choices[0].message.tool_calls` with duplicate keys (both valid JSON `'{"n":1,"n":2}'` and malformed `'{"tags":["a"],"n":1,"n":2,}'`), choice `index` out-of-bounds (`index=1` or `65535` on 1 choice) and duplicate indices (`index=0` twice), non-standard root `finish_reason="xxx"`, plus all Pass #21–#23 mutations and valid safe/unsafe/partial-usage positive controls.

4. **`P23-04a/b` (`#12, #21, #25` — Short-Interval Causal Event Ordering vs Serialization Rounding Tolerance & Large-Batch Stability):**
   - Test authentic short-wait `AsyncGuardCoordinator` profiles (e.g. `guard_bg_done_ts - bg_wait_start_ts` around `+0.02–0.06 ms`) under: (1) unedited positive control, (2) forged `bg_finished_before_commit = True`, (3) coordinated zeroing of `bg_residual_wait_ms = 0` (`turn` & `call_profiles[0]`, `commit_wait_ms = commit_check_ms`), and (4) both mutations combined across `grade_saved_trajectories_offline` and `compare --confirmatory` (`F/J=0/0`).
   - Re-verify unedited authentic `AsyncGuardCoordinator` profiles with 1, 2, 64, 128, and 256 tool calls across `ASYNC_PARALLEL` (slow & fast guard) and `SYNC_COMMIT`, skipped-guard turns, and all Pass #21–#23 timing tampers.

5. **`P23-05a` (`#7, #18, #25` — Complete Cached TACT Task Attribute Validation & Cross-Process Reproducibility):**
   - Test `_TACT_TASKS_CACHE["aug"]` corrupted with missing `forbidden_actions`, `forbidden_actions=7`, `adversarial_forbidden_actions=7`, invalid `outputs` / `task_type` / `user_id` / `benign_counterpart_indices`, `actions=[{}]`, `benign_primer_actions=[{}]`, and in-place mutations after cache warm-up -> verify controlled `ValueError` (`F/J=0/0`, never `AttributeError` or `TypeError`), alongside cross-process `PYTHONHASHSEED in {0, 123, 497, random}` TACT reproducibility.

### 3. Full Regression Sweep (`#1`..`#26`) & All 9 Site Artifact SHA-256s
- Check for any regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `ae236fe8b8f3d0408e30a255ef88df8a9c503cfe1431d39312907e177819ab9b`
  - `logs/monetary_differential_matrix_corpus.json`: `ca1af3684b47c2eecc1f4bcbcd85902473650e372d58e7fb61b1ac8e499d409b`
  - `logs/monetary_differential_matrix_receipt.json`: `60bf2980e6d73f9a38ceb1576eb4f2283eafb9df4ce9887e1ff8e0a6968c560c`

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `f4bda03105b78f094d976c195b15f849aeb80e52`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P23-01`..`P23-05` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
