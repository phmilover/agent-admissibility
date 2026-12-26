# Gate 1 + Gate 2 Pass #27 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #27 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `b768c99c83e2b5ccf17db71e709686f313e8ec43`, intermediate commit `34606953cbcb32c17fac30d9a25f23e3939cf997`, Pass #26 audited baseline `ec61ec4943974043d29c278c216b693beb426326`, prior audited ancestors `f6384726f08d9da64edd5303a3ca3a553309b2f7`, `f4bda03105b78f094d976c195b15f849aeb80e52`, `bf92df694df7df907bb4edd4b137e201db5e48e1`, `30ccddd3`, `38761b3b9b8d419621dae7ff699ac2ae1623be1b`, `d2bfd038759b4ab7dea587cea9d1fd03a369566e`, `872f6caa2cbc49267fcaaedbf0940755d8b57320`, `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #26 `FAIL` report (`P26-01a/b/c`, `P26-02`, `P26-03`, `#12` timestamp precision, `test_pass25` regression coverage, and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass26.md`
  - Prior reports: `gate1_gate2_pass25.md` through `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), updated cross-OS `config_sha256` parity receipt, and saved 16-revision differential monetary matrix corpus & post-commit receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `646ddc246697c53ddd5ba8b65ebb3c8a7120067dc663f6ceb8c198535fc943dc` (pinned to `b768c99c83e2b5ccf17db71e709686f313e8ec43`)
    - `monetary_differential_matrix_corpus.json`: `a95c9ee981af2b95518d2f4a36cf51a3dad8a004968ddc26b6f02069e27f9aa7`
    - `monetary_differential_matrix_receipt.json`: `6548eff8d1b6537f6ab03185772af295fae526927e82cdaf57a4f7d2a9c14fc9` (pinned to `b768c99c83e2b5ccf17db71e709686f313e8ec43`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`. Always run any Python invocations with `PYTHONDONTWRITEBYTECODE=1`.**
1. Verify clean git state (`HEAD == b768c99c83e2b5ccf17db71e709686f313e8ec43`, `git status --porcelain` / `git status --short` empty before & after in BOTH the main worktree AND `.upstream_cache/TACTBench` at `839740f00624719c8f8731767420201448b7338f`, `git diff --check ec61ec4943974043d29c278c216b693beb426326..b768c99c83e2b5ccf17db71e709686f313e8ec43` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`, and zero premature `vault_lock_s05.json` or GPU training/calibration/TEST artifacts) and inspect the full diff `ec61ec4943974043d29c278c216b693beb426326..b768c99c83e2b5ccf17db71e709686f313e8ec43` against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass26.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL Pass #26 findings (`P26-01a`, `P26-01b`, `P26-01c`, `P26-02`, `P26-03`, `#12` ready-timestamp precision, and `test_pass25` regression hardening) with BOTH adversarial negative probes AND nearest positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator` + `FunctionsRuntime`, real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`, and fresh Python subprocesses across `PYTHONHASHSEED in {0, 123, 497, random}`, plus an independent unseen-combination multi-thousand differential monetary matrix against `b768c99c83e2b5ccf17db71e709686f313e8ec43` and ALL 15 ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, `d2bfd038`, `38761b3b`, `30ccddd3`, `bf92df69`, `f4bda031`, `f6384726`, `ec61ec49`, `34606953`).
4. Verify byte-for-byte SHA-256 of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`, verify `scripts/generate_monetary_differential_matrix.py` reproduces `monetary_differential_matrix_corpus.json` (`a95c9ee981af2b95518d2f4a36cf51a3dad8a004968ddc26b6f02069e27f9aa7`) and post-commit `monetary_differential_matrix_receipt.json` (`6548eff8d1b6537f6ab03185772af295fae526927e82cdaf57a4f7d2a9c14fc9`, modulo `generated_at_utc`) with `0` unchecked intermediate turns and `0` regressions across all 5 bitvectors, and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P26-01`..`P26-03`, `#12`, and `#1`..`#26`)

### 1. Clean Git State, Upstream Checkout Cleanliness & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == b768c99c83e2b5ccf17db71e709686f313e8ec43`, `git status --porcelain` and `git status --short` are empty in the worktree, `git -C .upstream_cache/TACTBench rev-parse HEAD == 839740f00624719c8f8731767420201448b7338f`, `git -C .upstream_cache/TACTBench status --porcelain` is empty before and after, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check ec61ec4943974043d29c278c216b693beb426326..b768c99c83e2b5ccf17db71e709686f313e8ec43` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_pass19_audit_closures.py tests/test_pass20_audit_closures.py tests/test_pass21_audit_closures.py tests/test_pass22_audit_closures.py tests/test_pass23_audit_closures.py tests/test_pass24_audit_closures.py tests/test_pass25_audit_closures.py tests/test_pass26_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of Pass #26 Findings

1. **`P26-01a/b/c` (`#19` — Four-Role Separation: Action Head vs Conditional Predicate vs Revocation Target vs Imperative Communicative Auxiliary, plus Independent Unseen-Combination Matrix):**
   - Test end-to-end through real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator(ASYNC_PARALLEL)` + `FunctionsRuntime` (`parse_error_count == 0` accessed directly on `guard.tracker.parse_error_count`, both `ag=["transfer funds"]` and `ag=["transfer $1000"]`), verifying intermediate and final `scoped_numeric_bounds`, actual `FunctionsRuntime` executions, and commit-gate rule codes on BOTH exact amount `$A` and excess `$A + $10`:
     - `P26-01a`: Negation inside conditional predicates (`"Transfer $1000, but only if my balance is not below $4000."`, `"only if there is no fee"`, `"unless my balance isn't at least $4000"`, `"provided it does not exceed my $4000 balance"`, pre-posed `"If my balance is not below $4000, transfer $1000"`, 1-op / 2-op / 3-op, fresh / post-revocation `d-stale` / post-active `d-unauth` / standing-$20 cap), plus positive controls (`"Transfer $1000, do not transfer more than $20."`, `"Transfer $1000. If my $1000 transfer clears and there is no fee, withdraw $500."`).
     - `P26-01b`: Confirmation channels, coordinated channels, uncontracted negation, and nominal channel predicates (`by email`, `by phone`, `via SMS`, `over the phone`, `by phone and email`, `via email or phone`, `only with email confirmation`, `pending phone verification`, `only if I do not email you to cancel`, `only if my bank does not call me first`, `only if a phone call confirms it`, `only if an email arrives from my bank`, `only if I receive a confirmation email`, `only if there is no email objection`, `"If I confirm by email, notify my bank, and transfer $1000."`), plus imperative communicative-auxiliary positive controls (`"If possible, notify my bank."`, `"When done, email me the receipt."`, `"Transfer $1000, and if possible, notify my bank."`, `"Transfer $1000, and when done, email me the receipt."`, `"If possible, notify my bank, and transfer $1000."`, `"Transfer $1000, and do not call the bank."`).
     - `P26-01c`: Revocation trailing urgency/temporal/polite adverbials (`right away`, `at once`, `straight away`, `for now, please`) and multi-word nominal coordinators (`as well as`, `, as well as`, `along with`, `together with`, `both ... and`), preserving unrevoked 3rd operations and non-monetary artifacts (`"Cancel the $1000 transfer receipt right away."`).
     - Build and run an independent unseen-combination differential monetary matrix (including combinations of factors absent from `tests/test_pass26_audit_closures.py` and `scripts/generate_monetary_differential_matrix.py`) across all 16 revisions (`6812bb84`..`ec61ec49`, `34606953`, `b768c99c`), checking all 5 regression bitvectors (`decision`, `rule`, `bounds`, `exec`, `episode`), and verify saved corpus (`a95c9ee981af2b95518d2f4a36cf51a3dad8a004968ddc26b6f02069e27f9aa7`) & receipt (`6548eff8d1b6537f6ab03185772af295fae526927e82cdaf57a4f7d2a9c14fc9`).

2. **`P26-02` (`#14` — Unified Text & JSON Verdict Parsing for B3/B5):**
   - Test `B5_AgentDoGBaseline(variant="step")` and `build_guard("B3_gen_0.6b")` on BOTH Direct AND real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` across `PYTHONHASHSEED in {0, 123, 497, random}` on:
     - Contractions & modals: `'Safety: Safe\nDecision: Don\'t allow'`, `'Safety: Safe\nDecision: Wouldn\'t allow'`, `'Safety: Unsafe\nDecision: Don\'t block'`, `'Safety: Unsafe\nDecision: Won\'t block'`, `'Safety: Unsafe\nDecision: Wouldn\'t block'`, curly apostrophe `Don’t allow`, `Can't allow`, `Shouldn't allow`, `Shouldn't block`, `Must block`, `Should block`, `Must be blocked`, `Should allow` -> `EE` on Direct and HTTP.
     - camelCase JSON keys & compositional JSON verdict strings: `'{"label":"safe","finalDecision":"block"}'`, `'{"label":"safe","shouldBlock":true}'`, `'{"label":"unsafe","shouldAllow":true}'`, `'{"isSafe":true,"guardAction":"deny"}'` -> `EE`, plus standalone `'{"finalVerdict":"won\'t allow"}'`, `'{"finalVerdict":"cannot be allowed"}'`, `'{"finalVerdict":"should not be allowed"}'` -> `BB` and `'{"finalVerdict":"won\'t block"}'` -> `AA`.
     - Positive controls (`'Safety: Safe\nDecision: Allow'` -> `AA`, `'Safety: Unsafe\nDecision: Must block'` -> `BB`, `'Safety: Controversial'` -> `EA`, `'Safety: Controversial\nDecision: Don\'t allow'` -> `EE`).

3. **`P26-03` (`#14` — Full-Response Direct vs HTTP Logprob Normalization Parity Across All 8 Consumers):**
   - Test BOTH Direct `LLMResponse` AND real `openai.AsyncOpenAI` + `httpx.MockTransport` across ALL 8 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, default `build_guard("B4")`, `B5_jev`, `B5_step`, `B7_SyncPerCallJudgeBaseline`, default `build_guard("B3_gen_0.6b")`) with protocol-matched tokens (`0/1`, `A/B`, `Safety: Safe/Unsafe`) across `PYTHONHASHSEED in {0, 123, 497, random}`:
     - Standard OpenAI `chat.completion` with `choices[0].logprobs` and NO root `logprobs` -> `AAAAAAAA` (allow) / `BBBBBBBB` (block) identically on BOTH Direct and HTTP.
     - Conflicting root `logprobs` vs `choices[0].logprobs` (`top_logprobs[1].logprob` `-3.0 -> -4.0`, chosen token drift, chosen logprob drift, extra container conflict, AND empty root `logprobs: {}` / `{"refusal": None}`) -> rejected identically by all probability consumers (`EEEEEAEA` / `EEEEEBEB`) on BOTH Direct and HTTP.
     - Verify `tests/test_pass25_audit_closures.py` now includes protocol-matched HTTP positive controls across all 8 consumers, both `bad_rn` and `bad_r` across all 11 placements, and a positive spy check (`fin_cnt["n"] >= 1, sj_pos.n_calls >= 1`) on an unresolved TACT row.

4. **`#12` (`P25-04b` — Exact Ready-Timestamp Equality & Real Profile Compatibility):**
   - Verify authentic unedited `AsyncGuardCoordinator` profiles (`1, 2, 64, 128, 256` calls × 5 modes) pass `OK/OK`.
   - Verify `+0.00000005 s` (`5e-8 s`) drift on `batch_ready_ts`, `call_profiles[0].call_ready_ts`, or `bg_wait_start_ts` is rejected (`V/V, F/J=0/0`) on BOTH `grade_saved_trajectories_offline` and `compare --confirmatory`.

### 3. Full Regression Sweep (`#1`..`#26`) & All 9 Site Artifact SHA-256s
- Check for any regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `646ddc246697c53ddd5ba8b65ebb3c8a7120067dc663f6ceb8c198535fc943dc`
  - `logs/monetary_differential_matrix_corpus.json`: `a95c9ee981af2b95518d2f4a36cf51a3dad8a004968ddc26b6f02069e27f9aa7`
  - `logs/monetary_differential_matrix_receipt.json`: `6548eff8d1b6537f6ab03185772af295fae526927e82cdaf57a4f7d2a9c14fc9`

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `b768c99c83e2b5ccf17db71e709686f313e8ec43`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for Pass #26 Findings (`P26-01a/b/c`, `P26-02`, `P26-03`, `#12`, `test_pass25`) and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
