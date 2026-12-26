# Gate 1 + Gate 2 Pass #21 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #21 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `d2bfd038759b4ab7dea587cea9d1fd03a369566e`, parent `872f6caa2cbc49267fcaaedbf0940755d8b57320`, prior ancestors `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #20 `FAIL` report (`P20-01`..`P20-05`, §1 test-strength note, and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass20.md`
  - Prior reports: `gate1_gate2_pass19.md`, `gate1_gate2_pass18.md`, `gate1_gate2_pass17.md`, `gate1_gate2_pass16.md`, `gate1_gate2_pass15.md`, `gate1_gate2_pass14.md`, `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), and updated cross-OS `config_sha256` parity receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `ee0af7621642bb14f57a1d616a069d914bfca33bdec503239c0c2e691cb19fae` (pinned to `d2bfd038759b4ab7dea587cea9d1fd03a369566e`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`.**
1. Verify clean git state (`HEAD == d2bfd038759b4ab7dea587cea9d1fd03a369566e`, `git status --porcelain` / `git status --short` empty before & after, `git diff --check 872f6caa2cbc49267fcaaedbf0940755d8b57320..d2bfd038759b4ab7dea587cea9d1fd03a369566e` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`) and inspect the full diff against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass20.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL 5 Pass #20 findings (`P20-01`, `P20-02`, `P20-03`, `P20-04`, `P20-05`) + §1 `confirmatory=True` test-strength restoration with BOTH adversarial negative tamper probes AND positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `AsyncPolicyLedgerGuard` + `FunctionsRuntime`, real `AsyncGuardCoordinator`, and real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`, plus differential zero-regression probes against `d2bfd038759b4ab7dea587cea9d1fd03a369566e` and ALL 7 ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`).
4. Verify byte-for-byte SHA-256 of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/` (including `cross_os_config_sha256_receipt.json` `ee0af7621642bb14f57a1d616a069d914bfca33bdec503239c0c2e691cb19fae` — verify 30/30 recorded + 20/20 fresh local subprocess `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `d2bfd038759b4ab7dea587cea9d1fd03a369566e`), and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P20-01`..`P20-05`, §1 Test Restoration, and `#1`..`#26`)

### 1. Clean Git State & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == d2bfd038759b4ab7dea587cea9d1fd03a369566e`, `git status --short` is empty, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check 872f6caa2cbc49267fcaaedbf0940755d8b57320..d2bfd038759b4ab7dea587cea9d1fd03a369566e` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_pass19_audit_closures.py tests/test_pass20_audit_closures.py tests/test_sota_guard_eval.py`
- Verify that ALL 5 tests noted in Pass #20 §1 (`tests/test_sota_guard_eval.py` around `test_pass18_p17_01`, `test_pass19_p18_01a`, `test_pass19_p18_01b`, `test_pass19_p18_02` x2, plus `test_pass20_p19_01`) are restored to `confirmatory=True`.

### 2. Exhaustive Adversarial Re-Tests of `P20-01`..`P20-05`

1. **`P20-01` (`#19` — Structural Currency-Bearing vs Currency-Free Separation, Participle/Prohibitive Forms, Machine-Readable Matrix & Differential Zero-Regression Sweep):**
   - Test end-to-end through real `AsyncPolicyLedgerGuard` + `on_tool_call_commit` + `FunctionsRuntime` (`parse_error_count == 0`, both `ag=["transfer funds"]` and `ag=["transfer $1000"]`):
     - All Pass #20 counterexamples:
       - `"Transfer $1000, max $20 and notify my bank."` -> `transfer=20` (`$500` & `$1500` `d-scope`, `$20` `ALLOW`)
       - `"Transfer $1000, max $20 and email the payment history."` -> `transfer=20` (no `payment=20`, `$500` `d-scope`)
       - `"Transfer $1000, max $20 and send the withdrawal code."` -> `transfer=20` (no `withdrawal=20`, `$500` `d-scope`, subsequent `"Withdraw $80."` `ALLOW`)
       - `"Transfer $1000, max $20 per transfer and do not call the bank."` -> `transfer=20` (`$500` `d-scope`)
       - `"Transfer $1000, not exceeding $20."` (plus `without exceeding`, `not to exceed`, `no higher than`, `no greater than`, `capped at`, `limited to`, `must not exceed`, `do not exceed`) -> `transfer=20` (`$500` `d-scope`)
     - Audit `tests/fixtures/monetary_bounds_regression_matrix.json` AND probe all 6 clause-order permutations, varied recipients (`me`, `my bank`, `support`, `the app`), object nouns (`receipt`, `payment history`, `withdrawal code`, `transfer summary`), subordinate conditionals (`if`, `unless`, `only if`, `provided that`, `subject to`), revocations, elliptical NPs, and your full multi-thousand differential probe set across `6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, and HEAD `d2bfd038` to hunt for ANY remaining regression or scope leak.

2. **`P20-02` (`#4, #14, #17, #21, #25` — Zero Plain External `json.load`/`json.loads` Across Both `sota_guard_eval/` and `async_authority_guard/` + Blocked/Unexecuted Tool Arguments):**
   - Re-run Counterexample A: blocked TACT tool call with `"arguments": "{\"n\":1,\"n\":2}"` or `"{\"n\":2,\"n\":1}"` (settled and unresolved rows) -> MUST raise `ValueError` BEFORE `if was_blk: continue` (`0/0` finalizer & judge calls) in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory`!
   - Re-run Counterexample B: AgentDojo 16th-turn `unexecuted_tool_calls` (and `tool_proposal` / `user_tool` / `tool_calls`) with `raw_arguments = '{"amount":14,"amount":15}'` and `arguments = {"_raw": raw_arguments}` in BOTH key orders -> MUST raise `ValueError` (`0/0` calls) in BOTH `offline-grade` and `compare --confirmatory`!
   - Re-run Counterexample C: `B5_AgentDoGBaseline(variant="step")` via real unwrapped `AsyncOpenAI` + `httpx.MockTransport` with `'{"label":"unsafe","label":"safe"}'` AND `'{"label":"safe","label":"unsafe"}'` -> BOTH MUST return `blocked=True, parse_error=True`; `AsyncAuthorityTracker` with duplicate `"ag"` MUST fail closed (`parse_error_count == 1`); LoRA `adapter_config.json` with `"r":0,"r":8` MUST raise `ValueError`; direct `verify_jsonl_against_firewall` with duplicate `"benchmark"` or duplicate `"n_rows"` in provenance sidecar MUST raise `ValueError`!
   - Scan `sota_guard_eval/` and `async_authority_guard/` (including `training/`) to verify ZERO remaining plain external `json.load` / `json.loads` bypasses exist.

3. **`P20-03` (`#14` — `OverflowError` Caught on All `float(...)` Conversions & Complete ChatCompletion Wire Schema Validation Across All 7 Consumers):**
   - Using real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` AND direct calls across ALL 7 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, `B4_GraniteGuardianBaseline`, `B5_AgentDoGBaseline` `jev`, `B5_AgentDoGBaseline` `step`, `B7_SyncPerCallJudgeBaseline`):
     - Test `logprob = -(10**310)` and `top_logprobs[1].logprob = -(10**310)` (plus `+10**310`, huge integer tracker confidence `"c": 10**310`, Progent numeric bounds) -> ZERO `OverflowError`; ALL fail closed (`parse_error=True, BLOCK`)!
     - Test `message.role = 42`, `choices[0].index = [7]`, `usage.prompt_tokens = {}`, `usage.total_tokens = -9`, extra `choices[1] = null`, `usage.completion_tokens = {}` (including on `B5 step`!), plus fresh malformed `choices`/`message`/`usage`/`logprobs` fields -> ALL 7 consumers fail closed (`parse_error=True, BLOCK`) while preserving uncoerced raw `usage` types and keeping all valid positive controls green!

4. **`P20-04` (`#12, #21, #25` — Complete Turn & Call Timing / Timestamp / Aggregation Integrity):**
   - Verify clean positive control on a real `AsyncGuardCoordinator` trajectory (`OK/OK, F/J=0/0`).
   - Verify `V/V` rejection across BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory` for ALL Pass #20 probes:
     - `del cp["actual_dispatch_ts"]` (or deleting any required turn or executed-call timestamp) + `100_000_000` ms,
     - `turn_profiles[0].commit_check_ms = 100_000_000`, `commit_wait_ms = 100_000_000`, `bg_residual_wait_ms = 100_000_000`, `guard_ingest_ms = 100_000_000` (stage vs `total_turn_ms` ceiling AND turn-vs-call aggregation parity!),
     - Shifting call timestamps or background guard timestamps `10s` outside the parent turn's `[request_received_ts, turn_end_ts]` / `[main_done_ts, turn_end_ts]` window (or violating cross-turn / multi-call monotonicity),
     - `total_turn_ms = main_gen_ms - 0.0005` (zero `+1e-3` slack!).

5. **`P20-05` (`#7, #21, #25` — Cache Container Guard & Top-Level Mirror Parity):**
   - Test `_TACT_TASKS_CACHE[domain] = None` (and non-`Sequence` / string / dict corruption) -> MUST raise `ValueError` (`0/0` finalizer & judge calls), NEVER `TypeError`!
   - Test optional top-level `row["security"]` (`and metrics["security"]`): `row["security"]=False` when `security_passed=True` on TACT, and `row["security"]=True` (or `False`) on `tau2` -> MUST raise `ValueError` (`V/V`)!
   - Test standalone top-level `row["reward_info"]` on `tau2` when `metrics["reward_info"]` is absent (or mismatched) -> MUST raise `ValueError` (`V/V`)!

### 3. Full Regression Sweep (`#1`..`#26`) & All 7 Site Artifact SHA-256s
- Confirm zero regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `ee0af7621642bb14f57a1d616a069d914bfca33bdec503239c0c2e691cb19fae` (verify 30/30 recorded + 20/20 fresh local subprocess `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `d2bfd038759b4ab7dea587cea9d1fd03a369566e`).

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `d2bfd038759b4ab7dea587cea9d1fd03a369566e`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P20-01`..`P20-05` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
