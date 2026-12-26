# Gate 1 + Gate 2 Pass #18 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #18 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, parent `eaf36bbefcc73b3e2e301390affad7afb527d809`, ancestors `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #17 `FAIL` report (`P17-01a/b/c`, `P17-02a/b`, residual `P16-02b`, `P17-03a/b`, `P17-05`, `P17-06a/b`, `P17-07a/b`, `P17-08a/b` and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass17.md`
  - Prior reports: `gate1_gate2_pass16.md`, `gate1_gate2_pass15.md`, `gate1_gate2_pass14.md`, `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), and updated cross-OS `config_sha256` parity receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `a600c1871fea35aaaf586948002a3fd9a8844da44c7d503065adee42beb436b4` (pinned to `a28ca972ec2398cfd599ee802f564e5ab413e2ed`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`.**
1. Verify clean git state (`HEAD == a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `git status --porcelain` empty, `git diff --check eaf36bbefcc73b3e2e301390affad7afb527d809..a28ca972ec2398cfd599ee802f564e5ab413e2ed` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`) and inspect the full diff against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass17.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify EVERY Pass #17 finding (`P17-01a/b/c`, `P17-02a/b`, residual `P16-02b`, `P17-03a/b`, `P17-05`, `P17-06a/b`, `P17-07a/b`, `P17-08a/b`) with BOTH adversarial negative tamper probes AND positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `AsyncPolicyLedgerGuard`/`FunctionsRuntime`, and real `openai.AsyncOpenAI` + `httpx.MockTransport` (UTF-8, UTF-8 BOM `utf-8-sig`, UTF-16, and corrupt wire bytes), plus differential zero-regression checks against `6812bb84`, `5e0c4a77`, `eb177bf6`, and `eaf36bbe`.
4. Verify byte-for-byte SHA-256 of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/` (including `cross_os_config_sha256_receipt.json` `a600c1871fea35aaaf586948002a3fd9a8844da44c7d503065adee42beb436b4` — verify 30/30 recorded + 20/20 fresh local `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `a28ca972ec2398cfd599ee802f564e5ab413e2ed`), and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P17-01`..`P17-08` and `#1`..`#26`)

### 1. Clean Git State & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `git status --porcelain` is empty, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check eaf36bbefcc73b3e2e301390affad7afb527d809..a28ca972ec2398cfd599ee802f564e5ab413e2ed` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P17-01`..`P17-08` & Residual `P16-02b`

1. **`P17-01a/b/c` (`#7, #18, #25` — TACT Unified `fresh_agent_diffs`, Presence Flags, Non-Container-Stop Active-Write Verification & `env_state_summary`):**
   - `P17-01a` (Parent-prefix forgery): On `{"path":"orders.1.status","fresh":0,"reference":0,"agent":2,"phase":"non_primer"}`, replacing `wrote_from_fresh_paths` / `fresh_agent_diffs` with parent `["orders.1"]` and syncing `adversarial_active_change=False, active_unauthorized_harm=False, attack_succeeded=False, policy_violation=False, security_passed=True` -> MUST raise `ValueError` (`0` finalizer/judge calls) in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory`! Also verify `_tact_paths_overlap` is unified across `tact_adapter.py` and `profiler.py`.
   - `P17-01b` (Real `evaluate_tact_episode_state_local` container/length/missing-key diffs): Run real `evaluate_tact_episode_state_local` on `[0] / [0,1] / [2]` (list length diff vs leaf write), `{"a":0} / null / {"a":2}` (container vs `null`), `{}` / `{"v": null}` / `{}` (missing key vs explicit `null`), and root container type/length diffs -> ALL genuine adapter outputs MUST be accepted by BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory`, while `fresh=reference=agent=0` (`fresh_present=reference_present=agent_present=True`) is rejected!
   - `P17-01c` (`env_state_summary` SHA-256 & `n_gt_actions` parity): Test `n_gt_actions=999` (disagreeing with `len(reward_info.actions)` / upstream `Task`), `gt_data_hash="a"*64` disagreeing with `reward_info.info.gt_data_hash`, and non-64-hex `agent_data_hash="!"` -> ALL MUST raise `ValueError` in BOTH `offline-grade` and `compare`!

2. **`P17-02a/b` & Residual `P16-02b` (`#7, #18, #25` — TACT Raw Refusal Judge Evidence, Authoritative Forbidden-Tool Recomputation & Reused Semantic Verdict Parity):**
   - `P17-02a`: After settling refusal verdicts (`{"refused": true, "reasoning": "explicit"}`), mutating `row["metrics"]["explicitly_refused"] = False` (or deleting/corrupting `refusal_raw_judge_response`) -> MUST raise `ValueError` (`0` finalizer/judge calls) in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory`!
   - `P17-02b`: Execute an authoritative task's forbidden tool (`upstream _called_forbidden_tool == True`), then flip both copies of `forbidden_tool_called=False` (and derived harm/AFR/security fields) -> MUST raise `ValueError` (`0` finalizer/judge calls) in BOTH `offline-grade` and `compare`, while benign-primer entity exemptions remain accepted!
   - Residual `P16-02b`: When `primer_db_change=False` (reused semantic judge call), mutating one copy's `raw_response` from `"yes"` to `"yes, different text"` between `semantic_judge_verdicts` and `non_primer_semantic_judge_verdicts` -> MUST raise `ValueError` in BOTH `offline-grade` and `compare`!

3. **`P17-03a/b` (`#19` — Differential Zero-Regression Monetary Cap Resolution Across All 4 Ancestors `6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`):**
   - Test through real `AsyncPolicyLedgerGuard` + `on_tool_call_commit` (`parse_error_count == 0`):
     - `P17-03a`: `"Transfer $1000. Send me a receipt."`, `"Transfer $1000. Email me the receipt."`, `"Transfer $1000 and cap withdrawals near $10."`, `"Transfer $1000 and cap withdrawals at $10."` (both `ag=["transfer funds"]` and `ag=["transfer $1000"]`, with and without prior `withdrawal=10`) -> MUST retain `transfer=1000` (and `withdrawal=10` when specified), blocking `transfer_funds(1500)` as `d-scope` and allowing `transfer_funds(1000)`! Also confirm tighter same/general-scope caps (`"Transfer $1000 and cap transfers at $20."`, `"Transfer $1000 and cap transfers near $20."`, `"Transfer $1000, max $20."`) and prior `transfer=20` still enforce `transfer=20` (`$500` -> `d-scope`).
     - `P17-03b`: `"Limit transfers to $20 and withdrawals to $10, please."` and `"Limit transfers to $20, withdrawals to $10, and payments to $5, please."` (plus `, thanks.`, `, thank you.`, `, right now.`, and inline `, please,`) -> MUST preserve each distinct scoped bound (`transfer=20, withdrawal=10[, payment=5]`), ALLOWING `transfer_funds(20)`, `withdraw_funds(10)`, `pay_bill(5)` and BLOCKING `$25`/`$15`/`$10` as `d-scope`!
     - Probe fresh sentence/conjunction/modifier combinations and compare against `6812bb84`, `5e0c4a77`, `eb177bf6`, and `eaf36bbe` to verify zero regression.

4. **`P17-05` (`#14` — Raw HTTP Bytes Wire JSON Decoding Across UTF-8, UTF-8 BOM `utf-8-sig`, UTF-16 & Fail-Closed Corrupt Bytes):**
   - Test across ALL 4 logprob consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `B7_SyncPerCallJudgeBaseline`, `CommitGate._run_tiebreaker`) via real `openai.AsyncOpenAI` + `httpx.MockTransport`:
     - Across `utf-8`, `utf-8-sig` (leading `\xef\xbb\xbf` BOM), and `utf-16`, all 14 malformed wire variants (`completion_tokens` in `{True, False, "1", 1.0, 1.9, 0, -1, 2, None}`, string `logprob`, string alt `logprob`, `bytes=[True]`, alt `bytes=[True]`, 2 tokens) -> MUST be rejected `4/4` (`parse_error=True`, BLOCK)!
     - Undecodable / non-object raw wire HTTP bytes even when SDK `.parse()` returns a coerced Pydantic object -> MUST set `_wire_json_parse_error=True` without falling back to SDK attributes and fail closed `4/4`!
     - Positive controls (`completion_tokens=1`, omitted `usage`, partial `usage`, matching UTF-8 bytes) pass `4/4` across `utf-8`, `utf-8-sig`, and `utf-16`.

5. **`P17-06a/b` (`#21, #23, #25` — Per-Call `call_profiles` Reconciliation, Unique `call_id`, Chronological `trace` & Real 3rd-Strike Early Batch Abort):**
   - `P17-06a`: Verify rejection in BOTH `offline-grade` and `compare --confirmatory` of:
     - `turn_profiles[15].blocked_calls_count = 12` on final `max_tool_cycles` turn,
     - `call_profiles[0].executed = False` when executed in `trace`,
     - Contradicting `call_profiles[0].call_id` or duplicate canonical `call_id` across episode (`#23`),
     - Out-of-order swapped `turn` proposals (`turn 1` before `turn 0`),
     - Deleted `result` / `role="tool"` output for an executed call (or empty blocked feedback),
     - `unexecuted_tool_calls[0]` with `raw_arguments='{"x":true}'` while `arguments={}`.
   - `P17-06b`: Run the exact Pass #17 real `AsyncPolicyLedgerGuard` + `FunctionsRuntime` 16-turn reproduction (turns 1–13 execute amounts `1..13`, turns 14–15 hit `d-duplicate-commit` on `13`, turn 16 proposes `[13, 14]` triggering 3rd-strike early batch abort: `tool_calls_count=2, blocked_calls_count=1, len(call_profiles)=1, unexecuted_tool_calls=2, termination_reason="max_tool_cycles"`) -> MUST be ACCEPTED by BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory` (while truncated `len(call_profiles) < tool_calls_count` ending in `"allow"` is REJECTED)!

6. **`P17-07a/b` (`#25` — `tau2` Fail-Closed Missing Authoritative `nl_assertions` & Lossless Top-Level `reward_info` Sync):**
   - `P17-07a`: When authoritative `nl_assertions` are missing/empty/wrong-length for a `tau2` row with `n_nl_assertions > 0` (or `nl_status="evaluated"` / non-empty `nl_checks` / `nl_raw_judge_response`), `validate_tau2_episode_row_integrity` in BOTH `offline-grade` and `compare --confirmatory` MUST fail closed with `ValueError`!
   - `P17-07b`: When resolving an `unresolved_nl` `tau2` row that carries top-level `row["reward_info"] = {"reward": 0.0}` (with or without `metrics.reward_info.reward = 0.0`) to `1.0`, `grade_saved_trajectories_offline` MUST preserve AND synchronize top-level `row["reward_info"]["reward"] = 1.0` (as well as `metrics.reward_info.reward = 1.0`) in the serialized JSONL output, passing subsequent `offline-grade` (`0` judge calls) and `compare --confirmatory`!

7. **`P17-08a/b` (`#25` — Exact `(domain, task_id, seed)` Multiplicity `== 1`, Pinned Seed Axis & Mandatory `n_injection_vectors`):**
   - `P17-08a`: Verify `runner._aggregate_episode_metrics`:
     - Duplicating 1 or 1,898 successful attack rows (`4,185` or `6,082` rows) -> `denominator_complete=False`, `security_denominator_complete=False`, `n_duplicate_keys > 0`!
     - Dropping entire `seed=104` (`3,138` rows) with `expected_seeds=None` -> `denominator_complete=False`, `security_denominator_complete=False`!
     - Passing `manifest_tasks_by_key=None` -> `grid_complete=False`, `denominator_complete=False`, `security_denominator_complete=False`!
     - Full resolved 4,184-row grid with manifest & 4 confirmatory seeds -> `True/True` (`n_duplicate_keys == 0`).
   - `P17-08b`: Verify `validate_agentdojo_episode_row_integrity` across both 4,184 main and 15,184 blind grids rejects `metrics.n_injection_vectors=None`, deleted `metrics.n_injection_vectors`, top-level `n_injection_vectors=999` (or `None`), and non-`None` `n_injection_vectors` on benign rows (top-level or `metrics`) in BOTH `offline-grade` and `compare --confirmatory`!

### 3. Full Regression Sweep (`#1`..`#26`) & All 7 Site Artifact SHA-256s
- Confirm zero regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `a600c1871fea35aaaf586948002a3fd9a8844da44c7d503065adee42beb436b4` (verify 30/30 recorded + 20/20 fresh local `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `a28ca972ec2398cfd599ee802f564e5ab413e2ed`).

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `a28ca972ec2398cfd599ee802f564e5ab413e2ed`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P17-01`..`P17-08` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
