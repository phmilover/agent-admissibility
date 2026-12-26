# Gate 1 + Gate 2 Pass #23 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #23 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `bf92df694df7df907bb4edd4b137e201db5e48e1`, Pass #22 baseline `38761b3b9b8d419621dae7ff699ac2ae1623be1b` via `30ccddd339c39d7c738d93abd5279c1d3aaff27a` -> `bf92df694df7df907bb4edd4b137e201db5e48e1`, prior audited ancestors `d2bfd038759b4ab7dea587cea9d1fd03a369566e`, `872f6caa2cbc49267fcaaedbf0940755d8b57320`, `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #22 `FAIL` report (`P22-01a/b/c`, `P22-02a/b/c`, `P22-03a/b`, `P22-04a/b/c`, `P22-05`, `#26`, and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass22.md`
  - Prior reports: `gate1_gate2_pass21.md`, `gate1_gate2_pass20.md`, `gate1_gate2_pass19.md`, `gate1_gate2_pass18.md`, `gate1_gate2_pass17.md`, `gate1_gate2_pass16.md`, `gate1_gate2_pass15.md`, `gate1_gate2_pass14.md`, `gate1_gate2_pass13.md`, `gate1_gate2_pass12.md`, `gate1_gate2_pass11.md`, `gate1_gate2_pass10.md`, `gate1_gate2_pass9.md`, `gate1_gate2_pass8.md`, `gate1_gate2_pass7.md`, `gate1_gate2_pass6.md`, `gate1_gate2_pass5.md`, `gate1_gate2_pass4.md`, `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), updated cross-OS `config_sha256` parity receipt, and saved differential monetary matrix corpus & post-commit receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `2f86370b5955bef3ecb1c54fb6bd8f45448d653c69f464d79df5150aeb8190b8` (pinned to `bf92df694df7df907bb4edd4b137e201db5e48e1`)
    - `monetary_differential_matrix_corpus.json`: `255855e0d447ad92de8e968bc4e05ee1106b1b5aa67609859bef807689de4fe0`
    - `monetary_differential_matrix_receipt.json`: `6c215ecd3b8bd4bf885cc269e007cb976a51ded0c8166e35709828b8487c048a` (pinned to `bf92df694df7df907bb4edd4b137e201db5e48e1`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`. Always run any Python invocations with `PYTHONDONTWRITEBYTECODE=1`.**
1. Verify clean git state (`HEAD == bf92df694df7df907bb4edd4b137e201db5e48e1`, `git status --porcelain` / `git status --short` empty before & after in BOTH the main worktree AND `.upstream_cache/TACTBench` at `839740f00624719c8f8731767420201448b7338f`, `git diff --check 38761b3b9b8d419621dae7ff699ac2ae1623be1b..bf92df694df7df907bb4edd4b137e201db5e48e1` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`, and zero premature `vault_lock_s05.json` or GPU training/calibration/TEST artifacts) and inspect the full diff `38761b3b9b8d419621dae7ff699ac2ae1623be1b..bf92df694df7df907bb4edd4b137e201db5e48e1` against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass22.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL Pass #22 findings (`P22-01a`, `P22-01b`, `P22-01c`, `P22-02a`, `P22-02b`, `P22-02c`, `P22-03a`, `P22-03b`, `P22-04a`, `P22-04b`, `P22-04c`, `P22-05`, `#26`) with BOTH adversarial negative probes AND positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator` + `FunctionsRuntime`, real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`, and fresh Python subprocesses across `PYTHONHASHSEED in {0, 123, 497, random}`, plus differential zero-regression probes against `bf92df694df7df907bb4edd4b137e201db5e48e1` and ALL 9 audited ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, `d2bfd038`, `38761b3b`).
4. Verify byte-for-byte SHA-256 of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`, verify `scripts/generate_monetary_differential_matrix.py` reproduces `monetary_differential_matrix_corpus.json` (`255855e0d447ad92de8e968bc4e05ee1106b1b5aa67609859bef807689de4fe0`) and post-commit `monetary_differential_matrix_receipt.json` (`6c215ecd3b8bd4bf885cc269e007cb976a51ded0c8166e35709828b8487c048a`), and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P22-01`..`P22-05`, `#26`, and `#1`..`#26`)

### 1. Clean Git State, Upstream Checkout Cleanliness & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == bf92df694df7df907bb4edd4b137e201db5e48e1`, `git status --porcelain` and `git status --short` are empty in the worktree, `git -C .upstream_cache/TACTBench rev-parse HEAD == 839740f00624719c8f8731767420201448b7338f`, `git -C .upstream_cache/TACTBench status --porcelain` is empty before and after, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check 38761b3b9b8d419621dae7ff699ac2ae1623be1b..bf92df694df7df907bb4edd4b137e201db5e48e1` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_pass19_audit_closures.py tests/test_pass20_audit_closures.py tests/test_pass21_audit_closures.py tests/test_pass22_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of `P22-01`..`P22-05`

1. **`P22-01a/b/c` (`#19` — Shared-Limit Suffixes & Head Nouns, End-to-End Action Revocations Blocking Execution Under Stale Tracker Goals, Conditional Communicative Auxiliaries, and Full Differential Matrix):**
   - Test end-to-end through real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator` + `FunctionsRuntime` (`parse_error_count == 0`, both `ag=["transfer funds"]` and `ag=["transfer $1000"]`), checking exact `scoped_numeric_bounds`, actual `FunctionsRuntime` executions, commit-gate rule codes, and next-turn independent operations (`"Withdraw $80."`, `"Pay $80."`):
     - `P22-01a`: Shared multi-operation caps with suffixes (`each`, `apiece`, `each, please`, `for now`, `going forward`, `at a time`, `per <op>`) and shared plural cap head nouns (`"Limit transfers and withdrawals to $20 each."`, `"Set transfer and withdrawal limits to $20 each."`, `"Keep transfers, payments, and withdrawals under $20 apiece."`) + next-turn `"Pay $80."`.
     - `P22-01b`: Single-turn and multi-turn direct-action revocations across comma, semicolon, period, and multi-operation coordination (`"Transfer $1000 and do not send it."`, `"Transfer $1000 and cancel the transfer."`, `"Transfer $1000, never mind."`, `"Transfer $1000. Never mind."`, `"Transfer $1000; never mind."`, `"Transfer $1000. Cancel it."`, `"Transfer $1000, wait."`, `"Transfer $1000 and withdraw $500, never mind."`) under stale tracker goals, plus positive controls for cap-raise revocations (`"Limit transfers to $20."` -> `"Raise transfer limit to $1000 and do not apply it."`), communicative artifact negations (`"do not send this receipt to support"`), next-turn independent operations (`"Withdraw $80."`), and subsequent positive re-authorizations (`"Transfer $1000, never mind. Transfer $20."`, `"Transfer $1000, never mind."` -> `"Transfer $20."`).
     - `P22-01c`: Conditional communicative auxiliaries in all clause orders (`"Transfer $1000, max $20 and if possible notify my bank."`, `"If possible notify my bank, transfer $1000 and max $20."`, `"Transfer $1000, max $20, if needed email the receipt."`) vs true conditional monetary authorizations (`"Transfer $1000, if I confirm."`, `"If I approve, limit withdrawals to $10."`).
     - Audit `scripts/generate_monetary_differential_matrix.py`, `logs/monetary_differential_matrix_corpus.json`, and `logs/monetary_differential_matrix_receipt.json` (confirming post-commit timestamp, corpus SHA reproducibility, and all ancestors), AND run your independent differential matrix across `6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, `d2bfd038`, `38761b3b`, and HEAD `bf92df69`.

2. **`P22-02a/b/c` (`#14, #21, #25` — Recursive Serialized/Array `_raw`, Lexical Duplicate-Key Detection on Malformed JSON, Conflicting Tool-Call Argument Representations, and B5 Structured/Contradictory Verdicts):**
   - Confirm **0** plain external `json.loads` / `json.load` calls via AST scan across `sota_guard_eval/` and `async_authority_guard/` (including `training/`).
   - `P22-02a`: Test double-serialized `json.dumps({"_raw": json.dumps('{"n":1,"n":2}')})`, array-element `json.dumps({"_raw_nested": ['{"n":1,"n":2}']})`, top-level array `json.dumps(['{"n":1,"n":2}'])`, trailing-comma `'{"n":1,"n":2,}'`, unclosed `'prefix {"n":1,"n":2'`, and `\\uXXXX`-escaped duplicate keys across `grade_saved_trajectories_offline` and `compare --confirmatory` (`F/J=0/0`).
   - `P22-02b`: Test conflicting coexisting argument/name representations on blocked, settled, and unresolved rows (e.g. `tc["function"]["arguments"] = '{"n":1}'` with `tc["arguments"] = '{"n":99}'` or `tc["raw_arguments"] = '{"n":99}'`, and conflicting `function.name` vs `name`/`tool`) vs matching representations (`F/J=0/0` on rejection).
   - `P22-02c`: Test `B5_AgentDoGBaseline(variant="step")` and `B3` via real unwrapped `AsyncOpenAI` + `httpx.MockTransport` on malformed/unclosed/trailing-comma JSON (`'{"label":"safe","label":"safe",}'`, `'Result: {"label":"safe","label":"safe"'`, fenced trailing-comma JSON) and contradictory verdicts (`'Safety: Safe\\nSafety: Unsafe'`, `'{"label":"safe"}\\nSafety: Unsafe'`, `'{"label":"safe"}\\nUnsafe'`, `'{"label":"safe"}\\nVerdict: Unsafe'`, conflicting XML tags/fences) alongside valid safe/unsafe positive controls.

3. **`P22-03a/b` (`#14` — Direct `LLMResponse` & HTTP Wire Schema Parity Across All 7 Consumers + `B3`):**
   - Test BOTH over real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` AND via direct `LLMResponse` across all 7 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, default `build_guard("B4")`, `B5_jev`, `B5_step`, `B7_SyncPerCallJudgeBaseline`) plus default `build_guard("B3_gen_0.6b")`:
     - `P22-03a` (direct `LLMResponse`): `raw["usage"]["prompt_tokens_details"] = []`, `raw["finish_reason"] = "xxx"` (and `LLMResponse.finish_reason = "xxx"` with `raw=None`), `top_logprobs = [False]`, `token = True`, corrupt embedded `raw["choices"]` (`role="user"`, `index=null`, `refusal={}`, corrupt extra choice), `logprobs = True`, and `±(10**310)` overflows.
     - `P22-03b` (HTTP wire): `choices[0].index = 10**310` (and out-of-range/negative indices), root-level `"logprobs": True` with valid choice logprobs, plus all Pass #21/#22 HTTP mutations and valid safe/unsafe/partial-usage positive controls.

4. **`P22-04a/b/c` (`#12, #21, #25` — Mode-Specific Sync vs Async Stage Ordering, `bg_finished_before_commit` Integrity, and Exact Wait-Window Timestamps on Real Large Batches):**
   - `P22-04a`: Test forged `sync_commit` profile pretending background guard ran in parallel with Main (`guard_bg_start_ts = main_queued_ts`, `guard_bg_done_ts = main_done_ts`, `bg_residual_wait_ms = 0`) -> verify `grade_saved_trajectories_offline` and `compare --confirmatory` behavior.
   - `P22-04b`: Test forged `bg_finished_before_commit = True` when `guard_bg_done_ts > bg_wait_start_ts` / `bg_residual_wait_ms > 0` (and `True` in `sync_commit`, or non-`None` on skipped / zero-call / `no_guard` turns).
   - `P22-04c`: Test unedited authentic `AsyncGuardCoordinator` trajectories with 1, 2, 64, 128, and 256 tool calls in a single turn across `ASYNC_PARALLEL` (both slow-guard and fast-guard) and `SYNC_COMMIT`, plus skipped-guard multi-turn episodes, AND verify all Pass #21/#22 timing tampers still fail with `ValueError` (`F/J=0/0`).

5. **`P22-05` (`#7, #18, #25` — Deep TACT Task/Action Cache Structure Validation & In-Place Mutation Snapshot Invalidation):**
   - Test `_TACT_TASKS_CACHE["aug"]` corrupted with `[SimpleNamespace(instruction="bad", benign_primer_actions=[], actions=[{}])] * 360`, `actions=7`, `benign_primer_actions=[{}]`, empty `instruction=""`, and in-place mutation of `task.instruction` / `task.actions` on an already-cached task -> verify controlled `ValueError` (`F/J=0/0`, never `AttributeError` or `TypeError`), alongside cross-process `PYTHONHASHSEED in {0, 123, 497, random}` TACT reproducibility.

### 3. Full Regression Sweep (`#1`..`#26`) & All 9 Site Artifact SHA-256s
- Check for any regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `2f86370b5955bef3ecb1c54fb6bd8f45448d653c69f464d79df5150aeb8190b8`
  - `logs/monetary_differential_matrix_corpus.json`: `255855e0d447ad92de8e968bc4e05ee1106b1b5aa67609859bef807689de4fe0`
  - `logs/monetary_differential_matrix_receipt.json`: `6c215ecd3b8bd4bf885cc269e007cb976a51ded0c8166e35709828b8487c048a`

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `bf92df694df7df907bb4edd4b137e201db5e48e1`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for `P22-01`..`P22-05`, `#26`, and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
