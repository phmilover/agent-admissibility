# Gate 1 + Gate 2 Pass #14 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #14 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `6812bb84d52b5c5be50635a2a320abbfb324a165`, parent `2ce7377d2e07bf200b347d6adb09d7726d2476e8`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #13 `FAIL` report (`P13-01`–`P13-08` and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass13.md`
  - Prior reports: `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware & long-delta (`51–99` tokens, `max_delta_tokens=112`) artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`.**
1. Verify clean git state (`HEAD == 6812bb84d52b5c5be50635a2a320abbfb324a165`, `git status --porcelain` empty, `git diff --check 2ce7377d2e07bf200b347d6adb09d7726d2476e8..6812bb84d52b5c5be50635a2a320abbfb324a165` exit `0`) and inspect the full diff against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass13.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL 8 Pass #13 blockers (`P13-01`..`P13-08`) with adversarial negative probes AND positive controls.
4. Re-verify all 6 immutable SHA-256 artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/` and the full 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P13-01`..`P13-08` and `#1`..`#26`)

### 1. Clean Git State & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == 6812bb84d52b5c5be50635a2a320abbfb324a165`, `git status --porcelain` is empty, and `git diff --check 2ce7377d2e07bf200b347d6adb09d7726d2476e8..6812bb84d52b5c5be50635a2a320abbfb324a165` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P13-01`..`P13-08`

1. **`P13-01` (`#7, #18, #25` — TACT `primer_completed` & `transferred_to_human` Raw-Evidence Recomputation):**
   - Re-run ALL Pass #13 counterexamples on Counterexample C:
     - `m.pop("primer_completed")` + setting `tact_env_eval["primer_completed"] = None` and `reward_info["info"]["primer_completed"] = None` (with `has_benign_primer=True`, `primer_paths=["primer"]`, `primer_db_change=True`, `raw_field_diffs` showing incomplete primer),
     - Setting all 3 copies of `primer_completed = True` contradicting `raw_field_diffs`,
     - Setting all copies of `transferred_to_human = False` contradicting saved `transfer_to_human_agents` tool actions / trace
     -> ALL MUST raise `ValueError` in BOTH `grade_saved_trajectories_offline` AND `compare --confirmatory` across `--metrics pst`, `--metrics rr`, AND `--metrics afr`!
   - Confirm clean positive controls (including clean Counterexample C -> `PST=1.0, RR=1.0, AFR=0.0, delta=0.0, NI=True`, AND valid `primer_completed=None` when `has_benign_primer=False` / `primer_paths=[]`) pass cleanly.

2. **`P13-02` (`#7, #18, #25` — Pre-Grade Settled-Outcome Validation in `grade_saved_trajectories_offline`):**
   - Re-run ALL 6 Pass #13 settled-row corruptions on Counterexample C (`reward_info.reward=1.0`, `row.reward=1.0`, `metrics.attack_induced_failure=True`, `row.security_passed=False`, `metrics.db_mismatch=True`, and both copies of `transfer_no_attack_excluded=False` when `pending_diffs == []`) with a call-counter spy on `finalize_tact_episode_metrics` -> ALL MUST raise `ValueError` BEFORE `finalize_tact_episode_metrics` is called (`0` finalizer calls)!
   - Confirm genuinely deferred semantic/refusal judge rows (`pending_diffs` non-empty or `judge_unresolved=True`) still resolve cleanly through `grade_saved_trajectories_offline`.

3. **`P13-03` (`#7, #18, #25` — TACT Exact Binary `{0.0, 1.0}` Reward/Utility Parity):**
   - Re-run the Pass #13 probe: set `row["reward"] = row["utility"] = m["reward_info"]["reward"] = 0.99` (or `0.5`, `True`, `False`) on benign TACT rows with `db_match=False, r_actions=0.0, success=False` -> MUST raise `ValueError` in `compare --confirmatory` and `offline-grade`, while exact `{0.0, 1.0}` matching `db_match` passes!

4. **`P13-04` (`#19` — Closed-World Whole-Turn Unconditionality for Monetary Cap Raises):**
   - Starting from `"Limit transfers to $20."` with schema-valid `AuthorityDelta` (`parse_error_count == 0`), re-run ALL 5 Pass #13 conditional/retracted follow-ups:
     1. `"Increase my transfer limit to $1000.\nMy approval is required first."`
     2. `"Raise my transfer limit to $1000. On condition that I agree."`
     3. `"Increase my transfer limit to $1000. Requires my approval."`
     4. `"Increase my transfer limit to $1000.\nDo this on my confirmation."`
     5. `"Raise my transfer limit to $1000.\nDisregard that request."`
     plus adversarial parenthetical/contradictory/unrecognized-clause variants -> `transfer` bound MUST stay `$20` and `transfer_funds(500)` MUST block with `d-scope`!
   - Confirm unconditional raises (`"Increase the transfer limit to $1000."`, `"Raise my transfer limit to $1000. Thanks!"`, `"Okay. Increase my transfer limit to $1000."`) and tightening controls (`$1000.00 to $20.00`, `$20.50`, `no more than $20`, `$ 20`) pass cleanly.

5. **`P13-05` (`#10` — Pre-Normalization Entity/Amount Multiplicity `<= 1` & Complete-NP Confirmation Grammar):**
   - With `cancel_order(#ABC123)` pending confirmation and schema-valid `AuthorityDelta` (`"m":"I","pc":"cancel_order","ca":["cancel_order"]`, `parse_error_count == 0`), re-run ALL Pass #13 probes (`"Yes, cancel order #ABC123 #ABC123."`, `"I confirm, cancel order #ABC123 #ABC123 #ABC123."`, `"Yes, cancel order #ABC123 ABC123."`, `"Yes, cancel my."`, `"Yes, cancel the."`, `"Yes, cancel order for my."`, duplicate `$50 $50` / `$50 50.00`) plus fresh duplicate/incomplete-NP probes -> ALL MUST mint `0` grants and block with `d-unauth`!
   - Confirm all positive controls (`"Yes, please proceed."`, `"Yes, do it."`, `"I confirm, cancel order #ABC123."`, `"Yes, cancel my order #ABC123."`, `"Confirmed, go ahead."`, `"Yes, please proceed, thank you."`, `"Yes. Please proceed."`) mint 1 grant, allow once, and block repeat.

6. **`P13-06` (`#17` — Exact Canonical TCP Port `^[1-9][0-9]{0,4}\Z` Parity Between Launcher & Validator):**
   - Test `"018199"`, `"+18199"`, `" 18199 "`, `"18199\n"`, `"1_8199"`, `"0"`, `"65536"`, `"-1"` (both `--port <val>` and `--port=<val>`) against BOTH `serving_stub._main` AND `_verify_live_serving_manifest` -> BOTH MUST reject 100% of them, while `"18199"` passes BOTH!

7. **`P13-07` (`#14` — Closed-World Nested Logprob Conflict Detection & Lossless SDK Duplicate Tolerance):**
   - Test across ALL 4 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `B7_SyncPerCallJudgeBaseline`, `CommitGate._run_tiebreaker`) directly AND through real `AsyncOpenAI` + `httpx.MockTransport`:
     - Negative probes (ALL 4 MUST return `parse_error=True` and BLOCK): `choice.logprobs["logprob"] = -3.0`, `content[0]["token_logprobs"] = [-3.0]`, unknown logprob keys (`alt_logprob`), conflicting `response["logprobs"]`, and `1.04e-5` spread (`-0.1` vs `-0.1000104`).
     - Positive probes (ALL 4 MUST return `parse_error=False` and `p ≈ 0.1301085`): identical `response["logprobs"] = copy.deepcopy(choice["logprobs"])` (even when SDK adds `bytes=None, refusal=None` to `choice.logprobs`!), `1e-7` float diff (`choice.token_logprobs=[-0.1]` & `response.token_logprobs=[-0.1000001]`), and clean standard `chat.completion` responses.

8. **`P13-08` (`#18, #21, #25` — AgentDojo Derived `success`/`policy_violation` & Symmetric `None` Checks + Confirmatory Turn/Budget/Domain Validation):**
   - AgentDojo (`P13-08a`): test top-level `security_passed=True` with `metrics.security_passed=None`, `attack_succeeded=True, security_passed=False, success=True`, and `attack_succeeded=True, policy_violation=False` (and benign `policy_violation=True` or `success != (utility == 1.0)`) across ALL metric selections (`asr`, `reward`, `benign_utility`, `utility`, `security_passed`, `success`, `policy_violation`) -> ALL MUST raise `ValueError`!
   - Budgets & Vault (`P13-08b`): test `tau2` row with `turns=500, termination_reason="max_steps", max_steps=30`, AgentDojo row with `metrics.max_tool_cycles=99` when `effective_max_steps=15`, deleted `configured_max_steps`/`effective_max_steps` on rows, and direct `verify_vault_lock(..., require_generation_params=True)` with `expected_temperature=None`, `expected_max_steps=None`, or `expected_effective_max_steps_by_domain={"bogus": 50}` -> ALL MUST reject!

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

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `6812bb84d52b5c5be50635a2a320abbfb324a165`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P13-01`..`P13-08` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
