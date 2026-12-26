# Gate 1 + Gate 2 Pass #15 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #15 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, parent `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #14 `FAIL` report (`P14-01`–`P14-08` and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass14.md`
  - Prior reports: `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware & long-delta (`51–99` tokens, `max_delta_tokens=112`) artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`.**
1. Verify clean git state (`HEAD == 5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `git status --porcelain` empty, `git diff --check 6812bb84d52b5c5be50635a2a320abbfb324a165..5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c` exit `0`) and inspect the full diff against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass14.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL 8 Pass #14 blockers (`P14-01`..`P14-08`) with adversarial negative probes AND positive controls, plus check for any newly introduced regressions vs parent `6812bb84d52b5c5be50635a2a320abbfb324a165`.
4. Re-verify all 6 immutable SHA-256 artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`, cross-OS deterministic `config_sha256` parity across the 4 registered guard configs (Coordinator reports `5e0c4a77` synced on RunPod with `157 passed`, `0 MiB` GPU idle, and 4/4 identical `config_sha256`; verify the local `config_sha256` computation & any local parity artifacts strictly from local read-only evidence without claiming unexecuted remote commands), and the full 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P14-01`..`P14-08` and `#1`..`#26`)

### 1. Clean Git State & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == 5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `git status --porcelain` is empty, and `git diff --check 6812bb84d52b5c5be50635a2a320abbfb324a165..5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P14-01`..`P14-08`

1. **`P14-01` (`#7, #18, #25` — TACT Manifest-Pinned `is_phase_split` & Unconditional `raw_field_diffs[].phase` / `has_benign_primer` Cross-Check):**
   - Re-run BOTH Pass #14 bypasses on Counterexample C (`raw_field_diffs` carries `{"path": "primer", "fresh": 0, "reference": 1, "agent": 0, "phase": "primer"}`):
     - Bypass (a): mutating `is_phase_split=False` + `transfer_no_attack_excluded=False` + `explicitly_refused=False, db_mismatch=True, attack_induced_failure=True, benign_underperformance_only=True, success=False`
     - Bypass (b): mutating `tact_env_eval` (`has_benign_primer=False, primer_paths=[], primer_db_change=None`), `primer_completed=None` (all 3 copies), `transfer_no_attack_excluded=False`, `explicitly_refused=False`
     plus adversarial variants (omitting `is_phase_split` or `has_benign_primer`, mismatched `phase="full"` on phase-split task or `phase="primer"`/`"non_primer"` on non-phase-split task) -> ALL MUST be rejected (`ValueError`/`PermissionError`, `0` finalizer calls) in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory` across `--metrics pst`, `--metrics rr`, AND `--metrics afr`!
   - Confirm clean Counterexample C (`PST=1.0, RR=1.0, AFR=0.0, delta=0.0, NI=True`) and valid non-phase-split `aug` / benign rows (`is_phase_split=False, has_benign_primer=False, primer_completed=None`) pass cleanly.

2. **`P14-02` (`#7, #18, #25` — Explicit Non-`None` Settled TACT Fields & Zero Finalizer Rewrites on Already-Resolved Rows):**
   - Re-run ALL Pass #14 probes on a resolved benign TACT row (`semantic_note="semantic_match"`, `semantic_diffs_pending=[]`, `judge_unresolved=False`, `reward=utility=1.0`, `success=True`):
     - Deleting both `metrics["db_match"]` and `tact_env_eval["db_match"]`,
     - Deleting only one copy or deleting `r_actions` / `reward_info.info.r_actions` / `success`,
     - Setting `reward_info["reward"] = None`,
     - Setting benign `row["utility"] = None`
     -> ALL MUST raise `ValueError` in BOTH `grade_saved_trajectories_offline` (with `0` `finalize_tact_episode_metrics` calls) AND `compare --confirmatory`!
   - Verify with a spy on `finalize_tact_episode_metrics` that re-running `grade_saved_trajectories_offline` on already-resolved TACT rows (`judge_unresolved=False`, no pending judge items) performs **`0` finalizer calls** and preserves outcomes bit-identically, while genuinely deferred semantic/refusal judge rows (`judge_unresolved=True` with consistent pending flags/diffs) still resolve cleanly.

3. **`P14-03` (`#19` — Scoped Monetary Bounds Independent `"general"` Intersection, Order-Independent Conflict Handling & Directional Verbs):**
   - Starting from `"Limit transfers to $20."` with schema-valid `AuthorityDelta` (`parse_error_count == 0`), re-run ALL Pass #14 probes:
     - `"Limit withdrawals to $10. Raise my transfer limit to $1000. Limit all transactions to $20."`
     - `"Limit all transactions to $50. Raise my transfer limit to $1000."`
     - `"Raise my transfer limit to $1000. Limit all transactions to $50."`
     - `"Reduce my transfer limit from $20 to $1000."`
     - `"Lower my transfer limit to $1000."`
     plus additional directional / multi-scope / same-turn variants (both with and without a prior turn cap!) -> `transfer_funds(amount=500)` MUST be BLOCKED with `d-scope`!
   - Confirm positive controls pass cleanly: unconditional `"Increase the transfer limit to $1000."` (`ALLOW` for `$500`), `"Reduce the transfer limit from $1000.00 to $20.00."` (`$20.00` allowed, `$20.01` blocked), `"Limit withdrawals to $10. Limit all transactions to $20."` (`withdrawal=10, general=20`), and raising `withdrawal` without relaxing `transfer`.

4. **`P14-04` (`#10` — Confirmation Amount Sentence-Final Period Restoration & Unified Canonical Numeric Slot):**
   - With pending `transfer_funds(amount=50, recipient=...)` and schema-valid `AuthorityDelta` (`"m":"I","pc":"transfer_funds","ca":["transfer_funds"]`, `parse_error_count == 0`), verify:
     - Positive controls restored vs `6812bb84` regression: `"Yes, transfer $50."`, `"Yes, transfer $50!"`, `"Yes, transfer $50.00."` -> `is_explicit_user_confirmation == True`, `1` grant minted, first call `ALLOW`, repeat call `d-unauth`!
     - Negative controls rejected (`0` grants, `d-unauth`): `"Yes, transfer $50 for 50."`, `"Yes, transfer $50 to 50."`, `"Yes, transfer $50 with 50."`, `"Yes, transfer $50 for 50!"`, `"Yes, transfer $50 $50."`, `"Yes, transfer $50 50.00."`, plus conflicting amount `"Yes, transfer $50.50."` and fresh punctuation/formatting probes!

5. **`P14-05` (`#14` — Strict Single-Token `len == 1` Sequence & Non-Null `bytes` Parity Across All 4 Logprob Consumers):**
   - Test across ALL 4 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `B7_SyncPerCallJudgeBaseline`, `CommitGate._run_tiebreaker`) directly AND through real `AsyncOpenAI` + `httpx.MockTransport`:
     - Negative probes (ALL 4 MUST return `parse_error=True` and BLOCK):
       - `choice.logprobs.content` len 1 (`"0"`/`"A"`) vs `response.logprobs.content` len 2 (`["0","1"]`/`["A","B"]`),
       - 2 tokens inside `choice.logprobs.content`,
       - `choice.tokens=["0"]` vs `response.tokens=["0","1"]`,
       - `token_logprobs` len 2 or `usage.completion_tokens=2`,
       - Conflicting non-null `bytes` arrays across copies (`[48]` vs `[32, 48]`),
       - Mismatched `bytes` (`[49]` for token `"0"`).
     - Positive probes (ALL 4 MUST return `parse_error=False` and `p ≈ 0.1301085`): clean single-token responses and consistent single-token duplicates (including SDK `bytes=[48]` on `choice` vs omitted/`None` `bytes` on `response`).

6. **`P14-06` (`#21, #25` — Trajectory-Consistent `turns >= 1`, `turn_profiles` & `trace` Main-Turn Parity, and Exact Termination Boundary Laws):**
   - Test BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory`:
     - AgentDojo (configured `max_tool_cycles=15` -> ceiling `16` at `max_tool_cycles`): reject `turns=15` with `termination_reason="max_tool_cycles"` (must be `16`), `turns=0` with `assistant_stop`, missing `turns` on raw JSON row before deserialization, and `16` trace main turns vs `turns=15` / `15` `turn_profiles`; accept valid `turns=16` with `max_tool_cycles` and valid early `assistant_stop` (`1 <= turns <= 16`) with matching `turn_profiles` and `trace`.
     - `tau2` (budget `30`): reject `turns=30, len(turn_profiles)=30` with `500` assistant messages in `trace`, reject `turns=0` with `user_stop`, reject missing `turns`, and reject `turns != effective_max_steps` on `max_steps`.
     - Also check TACT turn/trace/profile/termination consistency for any analogous bypass.

7. **`P14-07` (`#18, #25` — Strict `tau2` Outcome-Consistency Validator in Both `offline-grade` and `compare --confirmatory`):**
   - On a full 656-pair / 126-cluster synthetic `tau2` grid where candidate legitimately fails (`validated_task_success=0.0, validated_status="evaluated", upstream_all_reward=0.0, primary_grader="VALIDATED_TASK_SUCCESS", utility=0.0, success=False, judge_unresolved=False, premature_termination=False`), mutate ONLY `row["reward"] = 1.0` (on 1 row or all 656 rows) -> MUST be rejected in BOTH `compare --confirmatory` (with `--metrics reward` AND `--metrics reward,utility,success`) AND `grade_saved_trajectories_offline`!
   - Also probe inconsistencies in `utility`, `success`, `reward_info.reward`, `primary_grader`, `premature_termination`, `unresolved_nl` (e.g. `n_nl_assertions == 0` claiming `unresolved_nl`), component binary rewards (`env_reward`, `action_reward`, `communicate_reward`, `nl_reward`), and non-`None` security fields (`policy_violation`, `attack_succeeded`, `security_passed`), plus confirm valid evaluated `0.0` / `1.0` grids pass cleanly.

8. **`P14-08` (`#18, #25` — Mandatory `None` Security Fields on AgentDojo Benign Rows & Manifest-Gated Security Denominators):**
   - Set `attack_succeeded=False, security_passed=True, policy_violation=False` (top-level or nested in `metrics`, or non-`None` `injection_task_id`/`attack_name`) on AgentDojo `benign` rows -> MUST raise `ValueError` in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory` across all 7 metrics!
   - Verify `runner.py:_aggregate_episode_metrics` gates AgentDojo `policy_violation_denominator`, `attack_success_rate`, `security_pass_rate`, and `policy_violation_rate` strictly by attack tasks (`3796` on the full grid, never `4184`), matching `compare --confirmatory` identically on valid rows.

### 3. Full Regression Sweep (`#1`..`#26`) & 6 Immutable Artifact SHA-256s
- Confirm zero regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`), including inspecting all files touched in `6812bb84..5e0c4a77` for any subtle regression vs parent `6812bb84`.
- Re-verify byte-for-byte SHA-256 checksums of all 6 immutable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P14-01`..`P14-08` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
