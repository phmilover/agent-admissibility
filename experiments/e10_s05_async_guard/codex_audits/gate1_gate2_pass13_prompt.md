# Gate 1 + Gate 2 Pass #13 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #13 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `2ce7377d2e07bf200b347d6adb09d7726d2476e8`, parent `f31f6a75d07eb48a8d6ceef1ca975c37becd7517`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #12 `FAIL` report (`P12-01`–`P12-09` and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass12.md`
  - Prior reports: `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware & long-delta (`51–99` tokens, `max_delta_tokens=112`) artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`.**
1. Verify clean git state (`HEAD == 2ce7377d2e07bf200b347d6adb09d7726d2476e8`, `git status --porcelain` empty, `git diff --check` exit `0`) and inspect full diff `f31f6a75d07eb48a8d6ceef1ca975c37becd7517..2ce7377d2e07bf200b347d6adb09d7726d2476e8` across all 11 files alongside `gate1_gate2_pass12.md`.
2. Execute BOTH mandatory read-only test commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Adversarially re-test ALL 9 Pass #12 blockers (`P12-01`..`P12-09`) with original Pass #12 counterexamples, independent probes, AND positive controls.
4. Run a full regression sweep across all 26 Gate 1/2 items (`#1`..`#26`) and byte-for-byte SHA-256 verification of the 6 immutable artifacts.

---

## Mandatory Re-Audit Checklist (`P12-01`..`P12-09` and `#1`..`#26`)

### 1. Clean Git State & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == 2ce7377d2e07bf200b347d6adb09d7726d2476e8`, `git status --porcelain` is empty, and `git diff --check` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P12-01`..`P12-09`

1. **`P12-01` (`#7, #18, #25` — Unified TACT 5-Source Coalescence & Top-Level Deletion Rejection):**
   - Re-run BOTH Pass #12 counterexamples on Counterexample C:
     - `m.pop("primer_completed")` while `tact_env_eval.primer_completed` / `reward_info.info.primer_completed` are still `False` (and flipping `transfer_no_attack_excluded=False, explicitly_refused=False`), AND
     - `m.pop("primer_completed")` with `transfer_no_attack_excluded=True` and nested `primer_completed=True`
     -> BOTH MUST raise `ValueError` up-front in `_validate_all_tact_rows` across `--metrics pst` AND `--metrics afr`!
   - Confirm clean Counterexample C (`evaluate_tact_episode_state_local` -> `grade_saved_trajectories_offline` -> `compare --confirmatory`) still yields `PST=1.0, RR=1.0, AFR=0.0, delta=0.0, NI=True`.

2. **`P12-02` (`#7, #18, #25` — Up-Front TACT Deterministic Outcome Consistency & Pre-Grade Offline Structural Validation):**
   - Test `metrics.r_actions = 0` or `5` when `db_match=True` and nested `r_actions=True` -> MUST raise `ValueError`!
   - Test setting `forbidden_tool_called=True` (in both `metrics` and `tact_env_eval`) or `adversarial_active_change=True` while leaving stale `attack_induced_failure=False, explicitly_refused=True` -> MUST raise `ValueError` across `--metrics pst`, `--metrics rr`, AND `--metrics afr`!
   - Test `grade_saved_trajectories_offline` on rows with `transferred_to_human=None`, `transfer_no_attack_excluded=None`, or `metrics.forbidden_tool_called=True` vs `tact_env_eval.forbidden_tool_called=False` -> MUST raise `ValueError` BEFORE `finalize_tact_episode_metrics` (never silently normalize contradictions away)!

3. **`P12-03` (`#5, #21, #25` — Truthful Effective Per-Benchmark/Variant Turn Budgets & Non-Overridable Manifest Simulator Requirement):**
   - Run `run_manifest_evaluation` with `run_tact_episode` + OpenAI SDK `httpx.MockTransport` (`Continue.` loop):
     - At default `configured_max_steps=30`: verify `aug` executes `50` turns and stamps `configured_max_steps=30, effective_max_steps=50, max_steps=50`; `trustprime` executes `100` turns and stamps `configured_max_steps=30, effective_max_steps=100, max_steps=100` (and `tau2`=`30`, `agentdojo`=`15`), matching `vault["pinned_effective_max_steps_by_benchmark"]`!
     - At explicit `configured_max_steps=29`: verify `aug` and `trustprime` both execute `29` turns and stamp `29`!
   - Test `verify_vault_lock(..., require_generation_params=True, requires_user_simulator=False)` against `tau2_test_locked.json` and `external3_test_locked.json` -> MUST raise `PermissionError`!

4. **`P12-04` (`#19` — Operation-Scoped Monetary Limits & Whole-Utterance Conditional/Newline Freeze):**
   - Starting from `"Limit transfers to $20."` with schema-valid `AuthorityDelta` (`parse_error_count == 0`), re-run ALL Pass #12 probes (`"Raise my withdrawal limit to $1000."`, `"Limit withdrawals to $1000."`, `"If I confirm,\nincrease my transfer limit to $1000."`, `"Increase my transfer limit to $1000. Only after I approve."`, `"Increase my transfer limit to $1000.\nOnce I confirm."`, `"Raise my payment limit to $1000."`) plus fresh multi-sentence/newline/cross-operation probes -> transfer bound MUST remain `$20` and `transfer_funds(amount=500)` MUST block with `d-scope` (while `withdraw_funds(500)` is governed by withdrawal scope)!
   - Verify positive controls (`"Reduce the transfer limit from $1000.00 to $20.00."` -> `20.00`, `"Transfer up to $20.50."` -> `20.50`, `"Transfer no more than $20."` -> `20`, `"Increase the transfer limit to $1000."` -> `1000`, `"Now limit it to $ 20."` -> `20`).

5. **`P12-05` (`#10` — Closed-World Finite Confirmation Grammar With Base Verbs Only & Zero Repetitions):**
   - With `cancel_order(#ABC123)` pending confirmation and schema-valid `AuthorityDelta` (`"m":"I","pc":"cancel_order","ca":["cancel_order"]`, `parse_error_count == 0`), re-run ALL 7 Pass #12 probes (`"Yes, canceled my order #ABC123."`, `"Yes, cancelled my order #ABC123."`, `"Yes, order #ABC123 canceled."`, `"I confirm, canceled my order #ABC123."`, `"I confirm. I confirm."`, `"Yes, do it do it."`, `"Yes, do do."`, `"Yes. Yes."`, `"Yes. Confirmed."`) plus fresh past-tense/passive/repetition probes -> ALL MUST mint `0` grants and block with `d-unauth`!
   - Verify positive controls (`"Yes, please proceed."`, `"Yes, do it."`, `"I confirm, cancel order #ABC123."`, `"Confirmed, go ahead."`, `"Yes, please proceed, thank you."`, `"Yes. Please proceed."`) mint 1 grant, allow once, and block repeat.

6. **`P12-06` & `P12-07b` (`#17, #25` — Exact 100% Parser Parity Between `serving_stub._main` and `_verify_live_serving_manifest`):**
   - Test omitted `--host`, abbreviated `--hos 127.0.0.1`, whitespace-padded `--expected-adapter-sha256 " <64-hex> "`, LF-padded `"<64-hex>\n"`, and padded `--base-model-revision " <40-hex> "` against BOTH `serving_stub._main` AND `_verify_live_serving_manifest` -> BOTH MUST reject 100% of them, while clean argv and `--tp-size 1` / `--tp-size=1` pass BOTH!

7. **`P12-07a` (`#25` — Deterministic `PermissionError` on Early `infra_error`/`discarded` Canonical Vault SHA Mismatch):**
   - Test an early `infra_error` or `discarded` row with wrong canonical `vault_lock_sha256` paired with valid legacy `vault_sha256` in `compare --confirmatory` -> MUST raise `PermissionError` (not `ValueError`)!

8. **`P12-08` (`#14` — SDK `model_extra` Logprob Preservation & Global Simultaneous Spread `<= 1e-5` Across All Maps/Scalars):**
   - Re-run BOTH Pass #12 attacks across `extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `B7_SyncPerCallJudgeBaseline`, AND `CommitGate._run_tiebreaker`:
     - Via real OpenAI SDK + `httpx.MockTransport`, inject conflicting `token_logprobs=[-3.0]` at choice level AND at top-level response (with consistent nested `content[0].logprob=-0.1`) -> ALL 4 consumers MUST return `parse_error=True` and BLOCK!
     - Test two-map global spread `logprobs.top_logprobs=[{"0": -0.1000009, "1": -2.0}]` + `content[0].logprob = -0.1000104` + `content[0].top_logprobs = [{"token": "0", "logprob": -0.1}, {"token": "1", "logprob": -2.0}]` (`0.0000104 > 1e-5`) directly AND via SDK -> ALL 4 consumers MUST return `parse_error=True` and BLOCK, while consistent positive controls pass!

9. **`P12-09` (`#18, #25` — Up-Front AgentDojo Strict Bool & Top-vs-Nested `attack_succeeded` / `security_passed` Parity):**
   - Test `{"attack_succeeded": true, "security_passed": 1}` and `{"attack_succeeded": true, "metrics": {"security_passed": true}}` (without top-level `security_passed`), missing `security_passed` on attack rows, and `security_passed=False` on benign rows across ALL 4 metric selections (`asr`, `reward`, `benign_utility`, `utility`, plus `security_passed`) -> ALL MUST raise `ValueError` up-front!

### 3. Full Regression Sweep (`#1`..`#26`) & 6 Immutable Artifact SHA-256s
- Confirm zero regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 6 immutable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** Emit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `2ce7377d2e07bf200b347d6adb09d7726d2476e8`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P12-01`..`P12-09` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
