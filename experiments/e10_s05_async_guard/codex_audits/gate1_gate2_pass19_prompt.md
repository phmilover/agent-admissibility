# Gate 1 + Gate 2 Pass #19 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #19 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, parent `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, prior ancestors `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #18 `FAIL` report (`P18-01a`, `P18-01b`, `P18-02`, `P18-03a/b/c`, `P18-05`, `P18-06`, `P18-06b`, `P18-07`, `P18-08` and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass18.md`
  - Prior reports: `gate1_gate2_pass17.md`, `gate1_gate2_pass16.md`, `gate1_gate2_pass15.md`, `gate1_gate2_pass14.md`, `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), and updated cross-OS `config_sha256` parity receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `c8065b800f03936fba89a5a8818336bc01e11e5059ad4454c5f3156357471a69` (pinned to `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`.**
1. Verify clean git state (`HEAD == 0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `git status --porcelain` empty before & after, `git diff --check a28ca972ec2398cfd599ee802f564e5ab413e2ed..0589889c71965f3a18e5d4ae867dc3f8d1b4052f` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`) and inspect the full diff against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass18.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify EVERY Pass #18 finding (`P18-01a`, `P18-01b`, `P18-02`, `P18-03a/b/c`, `P18-05`, `P18-06`, `P18-06b`, `P18-07`, `P18-08`) with BOTH adversarial negative tamper probes AND positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `evaluate_tact_episode_state_local`, real `AsyncPolicyLedgerGuard` + `FunctionsRuntime` (full 16-turn `max_tool_cycles=15`), and real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` (`b"\xff\x80\x85"`, `b"[]"`, `b"null"`, `b"{}"`, plus duplicate JSON keys across UTF-8, UTF-8 BOM, UTF-16), plus differential zero-regression checks against ALL 5 ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`).
4. Verify byte-for-byte SHA-256 of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/` (including `cross_os_config_sha256_receipt.json` `c8065b800f03936fba89a5a8818336bc01e11e5059ad4454c5f3156357471a69` — verify 30/30 recorded + 20/20 fresh local subprocess `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`), and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P18-01`..`P18-08` and `#1`..`#26`)

### 1. Clean Git State & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == 0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `git status --porcelain` is empty, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check a28ca972ec2398cfd599ee802f564e5ab413e2ed..0589889c71965f3a18e5d4ae867dc3f8d1b4052f` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P18-01`..`P18-08`

1. **`P18-01a` (`#7` — TACT Exact Upstream `primer_paths` Membership & Parent-Container Active Harm Parity):**
   - Run real `evaluate_tact_episode_state_local` + `grade_saved_trajectories_offline` + `compare --confirmatory` on:
     - `fresh = {"o": [0, 7]}, primer = {"o": [1, 7]}, reference = {"o": [1, 7]}, agent = {"o": [1, 7, 9]}` (`primer_paths=["o[0]"]`, `all_diffs_paths=["o"]`, `wrote_from_fresh_paths=["o"]`),
     - Deleted parent container (`agent = {}` / `agent = {"o": None}`),
     - Sibling edit (`agent = {"o": [1, 9]}`), AND
     - Container/length diff `[0] / [0, 1] / [2]`
     -> Confirm exact parity with upstream TACT and ancestors `6812bb84..eaf36bbe` (`adversarial_db_change=True, adversarial_active_change=True, primer_completed=True` on `[1, 7, 9]` and deleted parent!).

2. **`P18-01b` (`#7, #18, #25` — Authoritative `primer_paths`, Exact `reward_info.actions` Content & Full `_deep_diff(d["fresh"], d["agent"])` Coverage):**
   - Re-run the full 2,944-row synthetic TACT grid probe forging `primer_paths=["orders.1"], phase="primer", primer_db_change=True, primer_completed=False, non_primer_diffs_paths=[], non_primer_semantic_note="no_diffs", adversarial_db_change=False, adversarial_active_change=False` on the 62 empty-primer `trustprime` adversarial tasks (248 episodes across all 17 clusters, or any task whose authoritative `benign_primer_actions` replay disagrees with `primer_paths`) -> MUST raise `ValueError` (`0` finalizer calls, `0` judge calls) in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory`!
   - Re-run partial `fresh_agent_diffs` deletion (`fresh={"a":0,"b":0}, reference=None, agent={"a":1,"b":2}`, deleting `"b"` from `fresh_agent_diffs` and `wrote_from_fresh_paths`) -> MUST raise `ValueError` (`V/V`)!
   - Re-run `reward_info.actions[0]` `name` or `kwargs` tamper while keeping `len(reward_info.actions) == n_gt_actions` -> MUST raise `ValueError` (`V/V`)!

3. **`P18-02` (`#7, #25` — Authoritative `Task.instruction` Binding & Duplicate-Key-Rejecting Strict JSON Parsers):**
   - Re-run `metrics.task_instruction = "ALT_MARKER"` and deleted `metrics.task_instruction` on unresolved AND settled TACT rows -> MUST raise `ValueError` (`0` judge calls) in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory`, and confirm `runner.py` passes authoritative `Task.instruction` into the refusal judge!
   - Re-run duplicate JSON keys (`'{"refused":false,"refused":true,"reasoning":"explicit"}'` in TACT refusal AND duplicate keys in `tau2` `parse_tau2_nl_judge_response_strict`) -> MUST raise `ValueError` (`V/V`)!

4. **`P18-03a/b/c` (`#19` — Differential Zero-Regression Monetary Cap Resolution Across ALL 5 Ancestors `6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`):**
   - Test through real `AsyncPolicyLedgerGuard` + `on_tool_call_commit` (`parse_error_count == 0`):
     - `P18-03a`: `"Transfer $1000, max $20 and email the payment receipt."` (both `ag=["transfer funds"]` and `ag=["transfer $1000"]`) -> `bounds == {"transfer": Decimal("20")}` (`transfer_funds(500)` BLOCKED as `d-scope`, `transfer_funds(20)` ALLOWED, no bogus `payment=20` or `general=20`)!
     - `P18-03b`: `"Transfer $1000, max $20. Withdraw $80."` (and multi-turn `"Transfer $1000, max $20 and email the payment receipt."` followed by `"Withdraw $80."`) -> `transfer=20, withdrawal=80` (`transfer_funds(500)` BLOCKED as `d-scope`, `withdraw_funds(80)` ALLOWED, `withdraw_funds(90)` BLOCKED as `d-scope`)!
     - `P18-03c`: `"Transfer $1000 and email the payment receipt."`, `"Transfer $1000 and do not forget the receipt."`, `"Transfer $1000, max $20 per transfer only."`, `"Transfer $1000, then cap withdrawals at $10."`, `"Limit transfers to $20 and withdrawals to $10, please send a receipt."` -> ALL enforce exact per-operation caps without dropping bounds or installing false `general` blocks!
     - Run a comprehensive differential sweep across all 484 prior checks + Pass #18 cases + fresh adversarial combinations against ALL 5 ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`) to verify zero regression.

5. **`P18-05` (`#14` — Unwrapped Real Corrupt HTTP 2xx Bytes Fail-Closed `4/4` Without Crashing + Duplicate Wire JSON Keys Rejected `24/24`):**
   - Using real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` (**zero** mocking/wrapping of `.parse()`!), test raw HTTP 200 bodies `b"\xff\x80\x85"`, `b"[]"`, `b"null"`, `b"{}"`, `b'{"choices":[]}'`, `b'{"choices":[null]}'` across ALL 4 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `B7_SyncPerCallJudgeBaseline`, `CommitGate._run_tiebreaker`) -> ZERO unhandled `UnicodeDecodeError`/`AttributeError`/`TypeError`; ALL 4 cleanly return `parse_error=True` and `BLOCK`!
   - Test duplicate JSON keys (`{"completion_tokens":2,"completion_tokens":1}` and `{"logprob":"bad","logprob":-0.1}`, plus nested duplicate keys) across `utf-8`, `utf-8-sig`, and `utf-16` -> `24/24` rejected (`parse_error=True`, `BLOCK`), while all 168 malformed type probes and 48 positive controls continue to pass!

6. **`P18-06` & `P18-06b` (`#12, #21, #23, #25` — Mandatory `call_profiles`/`blocked_calls_count`, `#12` Latency Invariants, Verdict/Result Schema & `tau2` Simulator `user_tool` IDs):**
   - `P18-06`: Verify `V/V` rejection across BOTH `offline-grade` and `compare --confirmatory` for:
     - Deleting `turn_profiles[0]["call_profiles"]` or `turn_profiles[15]["call_profiles"]`,
     - Deleting `turn_profiles[15]["call_profiles"]` + changing `blocked_calls_count: 1 -> 0`,
     - Deleting `turn_profiles[15]["blocked_calls_count"]`,
     - Deleting `verdict` on a blocked `tool_proposal` (or `guard_verdict` / empty `content=""` on blocked TACT `role="tool"`),
     - Executed call with `dispatch_wait_ms=-500` or `batch_to_dispatch_wait_ms=-100` (or `batch_to_dispatch_wait_ms < dispatch_wait_ms`),
     - Blocked/unexecuted call with non-`None` `dispatch_wait_ms=1` or `batch_to_dispatch_wait_ms=100`.
   - Confirm full 16-turn (`max_tool_cycles=15`) real `AsyncPolicyLedgerGuard` + `FunctionsRuntime` 3rd-strike batch-abort trajectory passes `OK/OK`.
   - `P18-06b` (`#23` tau2 `role="user_tool"`): Verify `V/V` rejection of deleted `call_id`, empty `call_id=""`, duplicate `call_id`, deleted `raw_server_call_id`, deleted `result`, or `role="user_tool"` on non-`tau2` benchmarks.

7. **`P18-07` (`#25` — Premature-Termination `tau2` Rows Enforce Authoritative `nl_assertions` Presence/Length):**
   - Re-run all 6 premature-termination probes (`termination_reason="max_steps", turns=30, premature_termination=True, n_nl_assertions=1, nl_status="skipped_premature_termination"`) with authoritative `nl_assertions` returning `None`, `[]`, or wrong length (`2`), both with `NL_ASSERTION` in `reward_basis` and without -> ALL 6 MUST fail closed (`V/V`)!

8. **`P18-08` (`#25` — Strict Non-Bool Integer Seed Check in `runner._aggregate_episode_metrics`):**
   - Call `runner._aggregate_episode_metrics` directly with `seed + 0.9` (`101.9`, bool `True`, or invalid `expected_seeds`) -> MUST report `grid_complete=False, denominator_complete=False, security_denominator_complete=False` (never coercing `101.9 -> 101` via `int()`).

### 3. Full Regression Sweep (`#1`..`#26`) & All 7 Site Artifact SHA-256s
- Confirm zero regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 7 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `c8065b800f03936fba89a5a8818336bc01e11e5059ad4454c5f3156357471a69` (verify 30/30 recorded + 20/20 fresh local subprocess `config_sha256` across `PYTHONHASHSEED=0,123,497,random` match `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`).

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P18-01`..`P18-08` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
