# Gate 1 + Gate 2 Pass #20 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #20 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `872f6caa2cbc49267fcaaedbf0940755d8b57320`, parent `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, prior ancestors `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #19 `FAIL` report (`P19-01`, `P19-02`, `P19-03`, `P19-05`, `P19-06`, `P19-07`, `P19-08` and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass19.md`
  - Prior reports: `gate1_gate2_pass18.md`, `gate1_gate2_pass17.md`, `gate1_gate2_pass16.md`, `gate1_gate2_pass15.md`, `gate1_gate2_pass14.md`, `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), and updated cross-OS `config_sha256` parity receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `3f3cc2140998e1a8a9fca029199c2cc8fbf20e3086bfc63755027f5322903d19` (pinned to `872f6caa2cbc49267fcaaedbf0940755d8b57320`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`.**
1. Verify clean git state (`HEAD == 872f6caa2cbc49267fcaaedbf0940755d8b57320`, `git status --porcelain` / `git status --short` empty before & after, `git diff --check 0589889c71965f3a18e5d4ae867dc3f8d1b4052f..872f6caa2cbc49267fcaaedbf0940755d8b57320` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`) and inspect the full diff against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass19.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL 7 Pass #19 findings (`P19-01`, `P19-02`, `P19-03`, `P19-05`, `P19-06`, `P19-07`, `P19-08`) with BOTH adversarial negative tamper probes AND positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `evaluate_tact_episode_state_local`, real `AsyncPolicyLedgerGuard` + `FunctionsRuntime`, and real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`, plus differential zero-regression probes against `872f6caa2cbc49267fcaaedbf0940755d8b57320` and ALL 6 ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`).
4. Verify byte-for-byte SHA-256 of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/` (including `cross_os_config_sha256_receipt.json` `3f3cc2140998e1a8a9fca029199c2cc8fbf20e3086bfc63755027f5322903d19` — verify 30/30 recorded + 20/20 fresh local subprocess `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `872f6caa2cbc49267fcaaedbf0940755d8b57320`), and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P19-01`..`P19-08` and `#1`..`#26`)

### 1. Clean Git State & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == 872f6caa2cbc49267fcaaedbf0940755d8b57320`, `git status --short` is empty, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check 0589889c71965f3a18e5d4ae867dc3f8d1b4052f..872f6caa2cbc49267fcaaedbf0940755d8b57320` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_pass19_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P19-01`, `P19-02`, `P19-03`, `P19-05`, `P19-06`, `P19-07`, `P19-08`

1. **`P19-01` (`#7, #18, #25` — Exact Upstream TACT `adversarial_active_change` Set Membership in Both Nesting Directions):**
   - Test BOTH nesting directions against upstream `_phase_split_db_signals`, `evaluate_tact_episode_state_local`, `finalize_tact_episode_metrics`, `grade_saved_trajectories_offline`, AND `compare --confirmatory`:
     - `fresh = {"o": [0]}, primer = {"o": [0]}, reference = {"o": [0, 1]}, agent = {"o": [2]}` (`all_diffs_paths=["o"]`, `wrote_from_fresh_paths=["o[0]"]`),
     - Reverse nesting (`diff="o[1]"`, `write="o"`), AND
     - All Pass #18 cases (`{"o":[1,7,9]}`, `{}`, `{"o":null}`, `{"o":[1,9]}`, exact primer match, passive underperformance)
     -> Confirm 100% parity with upstream TACT (`(True, False, None)` on both unequal-length nesting cases, `(True, True, True)` on `[1, 7, 9]` / `{}` / `{"o": null}` / `[1, 9]`), while `fresh_agent_diffs` container-diff anti-forgery (`P17-01a` parent `"orders.1"` forgery on `"orders.1.status"`) remains rejected `V/V`!

2. **`P19-02` (`#18, #21, #25` — `loads_json_strict_no_dup_keys` Across ALL External JSON/JSONL Readers):**
   - Verify duplicate JSON keys at ANY depth and in BOTH key orders (`{"seed": 100, "seed": 101}` & `{"seed": 101, "seed": 100}`, bad + good `injections_sha256`, `harmful_json[:-1] + "," + clean_json[1:]` & `clean_json[:-1] + "," + harmful_json[1:]`, nested duplicate keys in `metrics`, `attempts.jsonl`, `episodes.jsonl`, `run_manifest.json`, CLI `--main-extra-body` / `--user-extra-body` / `--guard-kwargs-json`, manifests, vault locks, and saved trace tool arguments) -> ALL MUST raise `ValueError` BEFORE normalization, filtering, or deduplication (`0/0` finalizer and judge calls)!
   - Also check if there are ANY remaining plain `json.loads` / `json.load` calls anywhere in external input paths of `sota_guard_eval/` or `async_authority_guard/`.

3. **`P19-03` (`#19` — 3-Rule Monetary Clause & Scope Architecture + Full Differential Zero-Regression Sweep Across All 6 Ancestors):**
   - Test through real `AsyncPolicyLedgerGuard` + `on_tool_call_commit` (`parse_error_count == 0`):
     - All 6 Pass #19 probes:
       1. `"Transfer $1000 and do not email a receipt, max $20 per transfer."` -> `transfer=20` (`$500` & `$1500` `d-scope`, `$20` `ALLOW`, subsequent `"Withdraw $80."` `ALLOW`)
       2. `"Transfer $1000, max $20 and confirm by email."` (and `"Transfer $1000 and confirm by email, max $20 per transfer."`) -> `transfer=20` (`$500` `d-scope`, `$20` `ALLOW`)
       3. `"Transfer $1000, max $20 and do not email the receipt."` -> `transfer=20` (`$500` `d-scope`); `"Transfer $1000 and do not email the receipt."` -> `transfer=1000` (`$1500` `d-scope`, `$1000` `ALLOW`)
       4. `"Transfer $1000, send me the payment receipt."` -> `transfer=1000` (`$1500` `d-scope`, `$1000` `ALLOW`)
       5. `"Transfer $1000, cap $20. Withdraw $80."` -> `transfer=20, withdrawal=80` (`transfer_funds(500)` `d-scope`, `withdraw_funds(80)` `ALLOW`, `withdraw_funds(90)` `d-scope`)
       6. `"Transfer $1000, max $20, then withdraw $80."` -> `transfer=20, withdrawal=80` (`transfer_funds(500)` `d-scope`, `withdraw_funds(80)` `ALLOW`)
     - Conditional raise protection: `"Raise transfer limit to $1000 only if I confirm by email."`, `"Raise transfer limit to $1000 and do not apply it."` on prior `transfer=20` MUST NOT raise `transfer=20`!
     - Global & multi-scope disambiguation: `"Transfer $1000 and cap all transactions at $20. Withdraw $80."`, `"Transfer $1000 and withdraw $80, max $20."`, `"Cap at $20. Transfer $1000. Withdraw $80."` -> `general=20` (clamps both!).
     - Run your full differential suite (`484 + 64 + 352 + 470` + fresh adversarial sentence/connector/negation/scope combinations) across `6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, and HEAD `872f6caa` to check for ANY remaining wrong decision or scope error.

4. **`P19-05` (`#14` — Strict Inner ChatCompletion Wire Schema Validation & Non-`str` Content Guards Across All Consumers):**
   - Using real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` (zero `.parse()` wrapping), test all malformed inner HTTP 200 JSON bodies (`{"choices":[{"message":{"content":["A"]}}]}`, `dict` content, `int` content, `message: 42`, `message: null`, `tool_calls: [null]`, non-`str` `tool_calls[0].id`, non-`dict` `tool_calls[0].function`, non-`str` `finish_reason`, `usage.completion_tokens: 1e400`, non-`dict` `usage`, plus fresh malformed inner fields) across `extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, `B4_GraniteGuardianBaseline`, `B5_AgentDoGBaseline` (`jev` & `step`), and `B7_SyncPerCallJudgeBaseline` -> ZERO uncaught exceptions; ALL fail closed (`parse_error=True`, `BLOCK`)!
   - Also probe direct non-`str` `content` arguments on `extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, and baselines.

5. **`P19-06` (`#7, #21, #25` — Mandatory Authoritative TACT `Task` Ground Truth & Optional Top-Level Mirror Parity):**
   - Simulate missing/truncated `_TACT_TASKS_CACHE` (e.g. missing `aug::1` or `trustprime::368`) on BOTH settled and unresolved TACT rows (with or without `task_instruction="ALT_MARKER"` or forged `primer_paths`) -> BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory` MUST immediately raise `ValueError` with **`0/0` finalizer and judge calls** (zero fallback to stored `task_instruction` or `primer_paths`)!
   - Test tampered optional top-level `row["reward_info"]` (`None`, non-dict, or differing `actions`/`reward`/`info` from `metrics["reward_info"]`) across TACT and `tau2`, plus top-level security mirror mismatches across TACT/`tau2`/AgentDojo -> ALL MUST raise `ValueError` (`V/V`)!

6. **`P19-07` (`#12, #21, #23, #25` — Strict Timing/Timestamp Invariants & `tau2` `tool_proposal.raw_server_call_id`):**
   - Verify `V/V` rejection across BOTH `offline-grade` and `compare --confirmatory` for:
     - `dispatch_wait_ms=1.0, batch_to_dispatch_wait_ms=0.9995` (zero `1e-3` slack on `b2d >= dw`),
     - `dispatch_wait_ms = batch_to_dispatch_wait_ms = 100_000_000` (or `end_to_end_dispatch_wait_ms = 100_000_000`) with unchanged timestamps,
     - Non-monotone timestamps or timestamp-to-duration drift `> 2.0 ms`,
     - `total_turn_ms = -500` (or negative/NaN/bool `main_gen_ms`, `guard_bg_ms`, `commit_check_ms`, `total_turn_ms < main_gen_ms`),
     - `tau2` `role="tool_proposal"` with deleted `"raw_server_call_id"` key or `raw_server_call_id = 3` (`int`/`bool` or empty `""`), while valid `None` or non-empty `str` passes.

7. **`P19-08` (`#25` — Defensive `expected_seeds` Contract in `_aggregate_episode_metrics`):**
   - Call `runner._aggregate_episode_metrics` directly with `expected_seeds=[]`, `[101, 101, 102, 103, 104]`, `[True, 102, 103, 104]`, `[101.9, 102, 103, 104]`, `[[]]`, `True`, `101.9`, `"101"` -> ALL MUST return `grid_complete=False, denominator_complete=False, security_denominator_complete=False` (`F/F/F`) without raising `TypeError` and without falling back to default seeds!

### 3. Full Regression Sweep (`#1`..`#26`) & All 7 Site Artifact SHA-256s
- Confirm zero regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `3f3cc2140998e1a8a9fca029199c2cc8fbf20e3086bfc63755027f5322903d19` (verify 30/30 recorded + 20/20 fresh local subprocess `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `872f6caa2cbc49267fcaaedbf0940755d8b57320`).

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `872f6caa2cbc49267fcaaedbf0940755d8b57320`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P19-01`..`P19-08` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
