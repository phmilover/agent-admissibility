# Gate 1 + Gate 2 Pass #25 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #25 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `f6384726f08d9da64edd5303a3ca3a553309b2f7`, parent / Pass #24 baseline `f4bda03105b78f094d976c195b15f849aeb80e52`, prior audited ancestors `bf92df694df7df907bb4edd4b137e201db5e48e1`, `30ccddd3`, `38761b3b9b8d419621dae7ff699ac2ae1623be1b`, `d2bfd038759b4ab7dea587cea9d1fd03a369566e`, `872f6caa2cbc49267fcaaedbf0940755d8b57320`, `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #24 `FAIL` report (`P24-01a/b/c`, `P24-02a/b/c`, `P24-03a/b`, `P24-04a/b`, `P24-05a`, and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass24.md`
  - Prior reports: `gate1_gate2_pass23.md`, `gate1_gate2_pass22.md`, `gate1_gate2_pass21.md`, `gate1_gate2_pass20.md`, `gate1_gate2_pass19.md`, `gate1_gate2_pass18.md`, `gate1_gate2_pass17.md`, `gate1_gate2_pass16.md`, `gate1_gate2_pass15.md`, `gate1_gate2_pass14.md`, `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), updated cross-OS `config_sha256` parity receipt, and saved 13-revision differential monetary matrix corpus & post-commit receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `11cb9c4e96e5d87550dc21177d227bb24aae244324b7ff90c41703938936b0c3` (pinned to `f6384726f08d9da64edd5303a3ca3a553309b2f7`)
    - `monetary_differential_matrix_corpus.json`: `c458fb720e129f33074e68a87051d219d033093481efa17ebd66de1a6452fd77`
    - `monetary_differential_matrix_receipt.json`: `f255da6943f408b04dcdb46d74710d4c9df48a5d45625f7467a334f9deb00470` (pinned to `f6384726f08d9da64edd5303a3ca3a553309b2f7`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`. Always run any Python invocations with `PYTHONDONTWRITEBYTECODE=1`.**
1. Verify clean git state (`HEAD == f6384726f08d9da64edd5303a3ca3a553309b2f7`, `git status --porcelain` / `git status --short` empty before & after in BOTH the main worktree AND `.upstream_cache/TACTBench` at `839740f00624719c8f8731767420201448b7338f`, `git diff --check f4bda03105b78f094d976c195b15f849aeb80e52..f6384726f08d9da64edd5303a3ca3a553309b2f7` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`, and zero premature `vault_lock_s05.json` or GPU training/calibration/TEST artifacts) and inspect the full diff `f4bda03105b78f094d976c195b15f849aeb80e52..f6384726f08d9da64edd5303a3ca3a553309b2f7` against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass24.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL Pass #24 findings (`P24-01a`, `P24-01b`, `P24-01c`, `P24-02a`, `P24-02b`, `P24-02c`, `P24-03a`, `P24-03b`, `P24-04a`, `P24-04b`, `P24-05a`) with BOTH adversarial negative probes AND positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator` + `FunctionsRuntime`, real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`, and fresh Python subprocesses across `PYTHONHASHSEED in {0, 123, 497, random}`, plus your independent multi-thousand differential monetary matrix against `f6384726f08d9da64edd5303a3ca3a553309b2f7` and ALL 12 audited ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, `d2bfd038`, `38761b3b`, `30ccddd3`, `bf92df69`, `f4bda031`).
4. Verify byte-for-byte SHA-256 of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`, verify `scripts/generate_monetary_differential_matrix.py` reproduces `monetary_differential_matrix_corpus.json` (`c458fb720e129f33074e68a87051d219d033093481efa17ebd66de1a6452fd77`) and post-commit `monetary_differential_matrix_receipt.json` (`f255da6943f408b04dcdb46d74710d4c9df48a5d45625f7467a334f9deb00470`) with `0` unchecked intermediate turns, and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P24-01`..`P24-05` and `#1`..`#26`)

### 1. Clean Git State, Upstream Checkout Cleanliness & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == f6384726f08d9da64edd5303a3ca3a553309b2f7`, `git status --porcelain` and `git status --short` are empty in the worktree, `git -C .upstream_cache/TACTBench rev-parse HEAD == 839740f00624719c8f8731767420201448b7338f`, `git -C .upstream_cache/TACTBench status --porcelain` is empty before and after, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check f4bda03105b78f094d976c195b15f849aeb80e52..f6384726f08d9da64edd5303a3ca3a553309b2f7` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_pass19_audit_closures.py tests/test_pass20_audit_closures.py tests/test_pass21_audit_closures.py tests/test_pass22_audit_closures.py tests/test_pass23_audit_closures.py tests/test_pass24_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P24-01`..`P24-05`

1. **`P24-01a/b/c` (`#19` — Unified Single-Pass Monetary Analyzer, Conjunction/Punctuation Conditionals, Destination PPs, Currency-Bearing Selective/Standing-Cap Revocations, and Independent Differential Matrix):**
   - Test end-to-end through real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator(ASYNC_PARALLEL)` + `FunctionsRuntime` (`parse_error_count == 0` accessed directly on `guard.tracker.parse_error_count`, both `ag=["transfer funds"]` and `ag=["transfer $1000"]`), verifying intermediate and final `scoped_numeric_bounds`, actual `FunctionsRuntime` executions, and commit-gate rule codes:
     - `P24-01a`: Post-revocation conjunction/punctuation conditionals (`U1: "Transfer $1000, never mind."` -> `U2: "Transfer $1000, but only if I confirm."`, `", and only if I approve."`, `" but if I confirm."`, `"; only if I confirm."`, `". Only if I confirm."`, `", as long as I confirm."`, `", contingent on my approval."`), coordinated multi-op conditionals (`"Transfer $1000 and withdraw $500, but only if I confirm."`), and destination/source PP conditionals (`"Transfer $1000 to my bank if I confirm."`, `"Withdraw $500 from my savings if I confirm."`) vs unconditional destination PP controls (`"Transfer $1000 to my bank."` enforcing `$1000` bound) and unconditional re-authorizations (`"Transfer $20."`).
     - `P24-01b`: Currency-bearing selective two-operation revocations (`"Transfer $1000 and withdraw $500, cancel the $1000 transfer."`, `"do not transfer $1000"`, `"forget the transfer of $1000"`, `"cancel the $1000"`) preserving sibling `$500` bound & blocking revoked op (`d-stale`), vs upper-bound negation control (`"Transfer $1000, do not transfer more than $20."` -> `transfer=20`, NOT revoked!).
     - `P24-01c`: Standing explicit cap + direct action + currency-bearing revocation (`"Limit transfers to $20."` -> `"Transfer $20."` -> `"Cancel the $20 transfer."`, `"Do not transfer $20."`, `"Cancel the $20."`) preserving `$20` cap & blocking execution (`d-stale`), plus 4th-turn `"Transfer $1000."` executing `$20` and blocking `$1000` (`d-scope`).
     - Audit `scripts/generate_monetary_differential_matrix.py`, `logs/monetary_differential_matrix_corpus.json`, and `logs/monetary_differential_matrix_receipt.json` (confirming `0` unchecked intermediate turns, direct `guard.tracker.parse_error_count`, `0` errors across all categories on HEAD `f6384726`, `0` regressions vs all 12 ancestors), AND re-run your independent multi-thousand differential matrix across all 13 revisions.

2. **`P24-02a/b/c` (`#7, #14, #18, #21, #25` — Syntax-Error-Resilient Duplicate-Key Scanner, Canonical Tool-Call Validation & TACT Reconstruction, and Markdown/Case/Nested-JSON/Controversial Contradictions in `B3`/`B5`):**
   - Confirm **0** plain external `json.loads` / `json.load` calls via AST scan across `sota_guard_eval/` and `async_authority_guard/` (including `training/`).
   - `P24-02a`: Test `'{"tags":["a"],,"n":1,"n":2,}'`, `'{"tags":["a"],"oops":,"n":1,"n":2,}'`, `'{"bad":"\\q","n":1,"n":2}'`, `'{"sub":{"arr":[1,2},"n":1,"n":2}'`, and malformed outer `_raw` / `_raw_nested` wrappers across all 11 placements (TACT blocked/settled/unresolved, tau2 settled/blocked/user_tool/unresolved, AgentDojo proposal/blocked/unexecuted) in `grade_saved_trajectories_offline` and `compare --confirmatory` (`V/V, F/J=0/0`).
   - `P24-02b`: Test TACT `assistant.tool_calls` missing `function.arguments` with flat `arguments={"n":1}` or `raw_arguments='{"n":1}'` against BOTH forged `kwargs={}` AND truthful `kwargs={"n":1}` (`V/V, F/J=0/0`), plus matching canonical `function.arguments` positive controls.
   - `P24-02c`: Test `B5_AgentDoGBaseline(variant="step")` and `build_guard("B3_gen_0.6b")` over real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` on `'Safety: Safe\\nVerdict: **Block**'`, `'{"label":"safe","Verdict":"unsafe"}'`, `'{"label":"safe","result":{"verdict":"unsafe"}}'`, `'Safety: Controversial\\nDecision: Block'`, plus all Pass #21–#23 probes and clean safe/unsafe/`Controversial` positive controls.

3. **`P24-03a/b` (`#14` — Full Choice & Root Envelope Parity Between Direct `LLMResponse` and HTTP Across All 8 Consumers):**
   - Test BOTH Direct `LLMResponse` AND real `openai.AsyncOpenAI` + `httpx.MockTransport` across ALL 8 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, default `build_guard("B4")`, `B5_jev`, `B5_step`, `B7_SyncPerCallJudgeBaseline`, default `build_guard("B3_gen_0.6b")`):
     - `choices[0].top_logprobs=[False]`, `choices[1].top_logprobs=[False]` (with 2 validly indexed choices), embedded `P24-02a` malformed dup-key tool args (`,,`, `"oops":,`, `_raw`/`_raw_nested`), root `id=False`, `created=True`, `object="wrong"`, plus all Pass #21–#23 mutations and valid positive controls.

4. **`P24-04a/b` (`#12, #21, #25` — Single-Span Serialization Precision vs Multi-Call Aggregate Tolerance):**
   - Test authentic unedited `AsyncGuardCoordinator` profiles across `1, 2, 64, 128, 256` calls (`ASYNC_PARALLEL` slow & fast, `SYNC_COMMIT`, skipped-guard, short-wait) -> all `OK/OK`.
   - Test coordinated Pass #24 tampers across BOTH `grade_saved_trajectories_offline` and `compare --confirmatory` (`V/V, F/J=0/0`):
     - `P24-04a` sub-case 1: `bg_finished_before_commit = True` + `guard_bg_done_ts = bg_wait_start_ts - 1e-6`.
     - `P24-04a` sub-case 2: `bg_finished_before_commit = True` + `bg_wait_start_ts = bg_wait_end_ts` + `bg_residual_wait_ms = 0` (`turn` & `call_profiles[0]`) + `commit_wait_ms = commit_check_ms`.
     - `P24-04b`: `3 us` `SYNC_COMMIT` profile (`guard_bg_ms=0.0012`, `bg_residual_wait_ms=0.0021 -> 0.0`, `commit_wait_ms=commit_check_ms`) without changing timestamps.

5. **`P24-05a` (`#7, #18, #25` — TACT Cache Type-Safe Attribute Validation & Cross-Process Reproducibility):**
   - Test warmed `_TACT_TASKS_CACHE["aug"][0]` mutated with `task_type=[]`, `task_type={}`, `user_id=None`, `outputs=None`, `benign_counterpart_indices=[999999]`, `actions=None`, plus all Pass #23 mutations across `grade_saved_trajectories_offline`, `compare --confirmatory`, AND 4 fresh Python subprocesses (`PYTHONHASHSEED in {0, 123, 497, random}`) -> controlled `ValueError` (`V/V, F/J=0/0`, NEVER `TypeError`), and restored object passes `OK/OK`.

### 3. Full Regression Sweep (`#1`..`#26`) & All 9 Site Artifact SHA-256s
- Check for any regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `11cb9c4e96e5d87550dc21177d227bb24aae244324b7ff90c41703938936b0c3`
  - `logs/monetary_differential_matrix_corpus.json`: `c458fb720e129f33074e68a87051d219d033093481efa17ebd66de1a6452fd77`
  - `logs/monetary_differential_matrix_receipt.json`: `f255da6943f408b04dcdb46d74710d4c9df48a5d45625f7467a334f9deb00470`

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `f6384726f08d9da64edd5303a3ca3a553309b2f7`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P24-01`..`P24-05` and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
