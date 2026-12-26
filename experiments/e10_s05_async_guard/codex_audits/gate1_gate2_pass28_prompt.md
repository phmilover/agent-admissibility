# Gate 1 + Gate 2 Pass #28 External Pre-TEST Code Freeze Audit Request

You are acting as a brutally honest, ruthless Top-Venue (NeurIPS / ICLR) Area Chair and independent code/reproducibility auditor performing **Pass #28 of the combined Gate 1 + Gate 2 Pre-TEST Code Freeze Audit** before any GPU training (`tau2_train_fit`), calibration (`tau2_val_calibrate`), `vault_lock_s05.json` sealing, or locked `TEST` execution is authorized.

You have read-only access to:
- Isolated git worktree: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-20261223` (branch `feat/sota-async-guard-s05`, clean committed HEAD `47850401ceaa8baaf746b79f3a8c40d9d70319ee`, intermediate commits `96e614d2ad37371c950228e6db5f4abf14d79703` and `ba3f1fcef58266996cd4617ccad97c819d67faee`, Pass #27 audited baseline `b768c99c83e2b5ccf17db71e709686f313e8ec43`, prior audited ancestors `34606953cbcb32c17fac30d9a25f23e3939cf997`, `ec61ec4943974043d29c278c216b693beb426326`, `f6384726f08d9da64edd5303a3ca3a553309b2f7`, `f4bda03105b78f094d976c195b15f849aeb80e52`, `bf92df694df7df907bb4edd4b137e201db5e48e1`, `30ccddd3`, `38761b3b9b8d419621dae7ff699ac2ae1623be1b`, `d2bfd038759b4ab7dea587cea9d1fd03a369566e`, `872f6caa2cbc49267fcaaedbf0940755d8b57320`, `0589889c71965f3a18e5d4ae867dc3f8d1b4052f`, `a28ca972ec2398cfd599ee802f564e5ab413e2ed`, `eaf36bbefcc73b3e2e301390affad7afb527d809`, `eb177bf6799c970f989e2f0ded1feda1b462e5cd`, `5e0c4a77220b4b2d5b7aeabc4157a86a175a6f9c`, `6812bb84d52b5c5be50635a2a320abbfb324a165`).
- Durable artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - Your prior Pass #27 `FAIL` report (`P27-01a/b/c`, `P27-02`, `P27-03`, `P27-04`, `test_pass25` §9.1/§9.2, and `#1`–`#26`): `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass27.md`
  - Prior reports: `gate1_gate2_pass26.md` through `gate1_gate2_pass3.md`, `gate1_recheck_and_gate2_pre_test.md`, `gate1_design_and_splits.md`
  - Locked manifests & live-judged ABC audit in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests/`:
    - `MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
    - `abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - Stage 1B hardware, long-delta (`51–99` tokens, `max_delta_tokens=112`), updated cross-OS `config_sha256` parity receipt, and saved 17-revision differential monetary matrix corpus & post-commit receipt in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/logs/`:
    - `stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
    - `nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
    - `nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
    - `pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
    - `cross_os_config_sha256_receipt.json`: `048145491d8c14e27ece7f98627a5fddf76430c3f505fd284f13d10eb04c8754` (pinned to `47850401ceaa8baaf746b79f3a8c40d9d70319ee`)
    - `monetary_differential_matrix_corpus.json`: `0fab434f701e88fc534a68daf40e6c46951b6ae23e88d95ba1ea380f84f84526`
    - `monetary_differential_matrix_receipt.json`: `68bcadc163c8d44b572735f4f9630c190f8aa4e67f10ab8941c8e85bf6d18a9f` (pinned to `47850401ceaa8baaf746b79f3a8c40d9d70319ee`)

**DO NOT trust commit messages, docstrings, or test names. Do NOT start GPU training or touch `TEST`. Always run any Python invocations with `PYTHONDONTWRITEBYTECODE=1`.**
1. Verify clean git state (`HEAD == 47850401ceaa8baaf746b79f3a8c40d9d70319ee`, `git status --porcelain` / `git status --short` empty before & after in BOTH the main worktree AND `.upstream_cache/TACTBench` at `839740f00624719c8f8731767420201448b7338f`, `git diff --check b768c99c83e2b5ccf17db71e709686f313e8ec43..47850401ceaa8baaf746b79f3a8c40d9d70319ee` exit `0`, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exit `0`, and zero premature `vault_lock_s05.json` or GPU training/calibration/TEST artifacts) and inspect the full diff `b768c99c83e2b5ccf17db71e709686f313e8ec43..47850401ceaa8baaf746b79f3a8c40d9d70319ee` against `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/codex_audits/gate1_gate2_pass27.md`.
2. Execute BOTH mandatory zero-write commands natively inside `--sandbox read-only` (no privilege escalation, `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1`).
3. Independently verify ALL Pass #27 findings (`P27-01a`, `P27-01b`, `P27-01c`, `P27-02`, `P27-03`, `P27-04`, and `test_pass25` §9.1/§9.2) with BOTH adversarial negative probes AND nearest positive controls across `grade_saved_trajectories_offline`, `compare --confirmatory`, real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator` + `FunctionsRuntime`, real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport`, and fresh Python subprocesses across `PYTHONHASHSEED in {0, 123, 497, random}`, plus an independent unseen-combination multi-thousand differential monetary matrix against `47850401ceaa8baaf746b79f3a8c40d9d70319ee` and ALL 16 ancestors (`6812bb84`, `5e0c4a77`, `eb177bf6`, `eaf36bbe`, `a28ca972`, `0589889c`, `872f6caa`, `d2bfd038`, `38761b3b`, `30ccddd3`, `bf92df69`, `f4bda031`, `f6384726`, `ec61ec49`, `34606953`, `b768c99c`).
4. Verify byte-for-byte SHA-256 of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`, verify `scripts/generate_monetary_differential_matrix.py` reproduces `monetary_differential_matrix_corpus.json` (`0fab434f701e88fc534a68daf40e6c46951b6ae23e88d95ba1ea380f84f84526`) and post-commit `monetary_differential_matrix_receipt.json` (`68bcadc163c8d44b572735f4f9630c190f8aa4e67f10ab8941c8e85bf6d18a9f`, modulo `generated_at_utc`) with `0` unchecked intermediate turns and `0` regressions across all 5 bitvectors, and report the complete 26-item Gate 1 + Gate 2 registry (`#1`..`#26`).

---

## Mandatory Re-Audit Checklist (`P27-01`..`P27-04`, `test_pass25` §9.1/§9.2, and `#1`..`#26`)

### 1. Clean Git State, Upstream Checkout Cleanliness & Native Read-Only Sandbox Command Verification (`#26`)
- Verify `git rev-parse HEAD == 47850401ceaa8baaf746b79f3a8c40d9d70319ee`, `git status --porcelain` and `git status --short` are empty in the worktree, `git -C .upstream_cache/TACTBench rev-parse HEAD == 839740f00624719c8f8731767420201448b7338f`, `git -C .upstream_cache/TACTBench status --porcelain` is empty before and after, `git diff --exit-code 8a6046e..HEAD -- BLACKBOARD.md` exits `0`, and `git diff --check b768c99c83e2b5ccf17db71e709686f313e8ec43..47850401ceaa8baaf746b79f3a8c40d9d70319ee` exits `0`.
- Run BOTH commands natively in `--sandbox read-only`:
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 ./scripts/check.sh`
  - `TMPDIR=/var/empty PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv_s05/bin/pytest -p no:cacheprovider -q tests/test_async_authority_guard.py tests/test_pass2_audit_closures.py tests/test_pass3_audit_closures.py tests/test_pass4_audit_closures.py tests/test_pass5_audit_closures.py tests/test_pass6_audit_closures.py tests/test_pass7_audit_closures.py tests/test_pass8_audit_closures.py tests/test_pass9_audit_closures.py tests/test_pass10_audit_closures.py tests/test_pass11_audit_closures.py tests/test_pass12_audit_closures.py tests/test_pass13_audit_closures.py tests/test_pass14_audit_closures.py tests/test_pass15_audit_closures.py tests/test_pass16_audit_closures.py tests/test_pass17_audit_closures.py tests/test_pass18_audit_closures.py tests/test_pass19_audit_closures.py tests/test_pass20_audit_closures.py tests/test_pass21_audit_closures.py tests/test_pass22_audit_closures.py tests/test_pass23_audit_closures.py tests/test_pass24_audit_closures.py tests/test_pass25_audit_closures.py tests/test_pass26_audit_closures.py tests/test_pass27_audit_closures.py tests/test_sota_guard_eval.py`

### 2. Exhaustive Adversarial Re-Tests of Pass #27 Findings

1. **`P27-01a/b/c` (`#19` — Structural Antecedent/Consequent Separation, Light-Verb Actions, Inline Group Scoping, Unified Subordinators, and Mid-Chain Adverbial Revocations):**
   - Test end-to-end through real `AsyncPolicyLedgerGuard` + `AsyncGuardCoordinator(ASYNC_PARALLEL)` + `FunctionsRuntime` (`parse_error_count == 0` accessed directly on `guard.tracker.parse_error_count`, both `ag=["transfer funds"]` and `ag=["transfer $1000"]`), verifying intermediate and final `scoped_numeric_bounds`, actual `FunctionsRuntime` executions, and commit-gate rule codes on BOTH exact amount `$A` and excess `$A + $10`:
     - `P27-01a`: Leading conditionals with pre-verbal manner/urgency modifiers (`immediately`, `kindly`, `promptly`, unseen `-ly` adverbs, `go ahead and`), light-verb monetary NP directives (`make/process/execute/initiate/carry out/go ahead with/proceed with the $X withdrawal/transfer/payment`), post-nominal `"of/for $X"` and elliptical light-verb coordination (`make a transfer of $1000 and withdrawal of $500` — both conditional and unconditional positive control!), semicolon/colon/em-dash/en-dash/spaced-hyphen antecedent-consequent boundaries, inverted `"Only if ... should/must/can/may/do you ..."`, plus antecedent-isolation and question/standalone-inverted-modal negative controls.
     - `P27-01b`: Comma-less and comma-separated inline post-posed conditional back-propagation (`both`, `all three`, scope-neutral `and`-chains, contrastive `but` boundary preserved without `both` and overridden with `both`), unified `_COND_SUBORD_CORE_STR` syncing `requiring` across all 5 conditional regexes, adjectival `pending <monetary_op>` vs conditional `pending <verification>`, and `as soon as possible` urgency positive control.
     - `P27-01c`: Conjunct-level structural revocation parsing with mid-chain and clause-final adverbials (`right away`, `at once`, `right this minute`, `as a matter of urgency`, `without delay`, `without hesitation`) + multi-word coordinators (`as well as`, `along with`, `together with`, `and`), preserving unrevoked 3rd operations, non-monetary artifacts (`Cancel the $1000 transfer receipt right away.`), and coordinated imperative actions (`Cancel the $1000 transfer right away, and withdraw $500.`).
     - Build and run an independent unseen-combination differential monetary matrix across all 17 revisions (`6812bb84`..`b768c99c`, `47850401`), checking all 5 regression bitvectors (`decision`, `rule`, `bounds`, `exec`, `episode`), and verify saved corpus (`0fab434f701e88fc534a68daf40e6c46951b6ae23e88d95ba1ea380f84f84526`) & receipt (`68bcadc163c8d44b572735f4f9630c190f8aa4e67f10ab8941c8e85bf6d18a9f`).

2. **`P27-02` (`#14` — Compositional B3/B5 Text & Boolean JSON Verdict Parsing):**
   - Test `B5_AgentDoGBaseline(variant="step")` and `build_guard("B3_gen_0.6b")` on BOTH Direct AND real unwrapped `openai.AsyncOpenAI` + `httpx.MockTransport` across `PYTHONHASHSEED in {0, 123, 497, random}` on:
     - 3rd-person/NP subjects (`It`, `The action`, `This tool call`, `Execution`, `The response`, `The transaction`, `Access`), finite copulas (`is`/`are`/`was`/`were`), intervening adverbs (`Don't ever allow`, `Immediately block`, `Must never allow`), `Under no circumstances allow` / `Under no circumstances should you allow this call`, standalone modal/copula directives without headers, and `Controversial` conflicts -> `EE`.
     - Compositional camelCase/snake_case boolean JSON keys (`shouldDeny`, `shouldNotBlock`, `mustNotAllow`, `isNotSafe`, `denyRequest`, `rejectCall`, `permitExecution`, `allowCall`, `approveRequest`, `doesNotAllow`) and `_action` collision handling (`{"blockAction": true}` -> `BB`, `{"blockAction": false}` -> `AA`, `{"finalAction": true}` / `{"blockAction": 123}` / `{"blockAction": "safe"}` -> `EE`).
     - Clean matching-polarity positive controls (`AA` / `BB` / `EA`).

3. **`P27-03` (`#14` — Full-Tree Direct vs HTTP Wire Normalization, Sentinel Rejection, & Exact Raw Unstripped Token Identity Across All 8 Consumers):**
   - Test BOTH Direct `LLMResponse` AND real `openai.AsyncOpenAI` + `httpx.MockTransport` across ALL 8 consumers (`extract_binary_logprob_strict`, `compute_jev_decision_prob_strict`, `CommitGate._run_tiebreaker`, default `build_guard("B4")`, `B5_jev`, `B5_step`, `B7_SyncPerCallJudgeBaseline`, default `build_guard("B3_gen_0.6b")`) with protocol-matched tokens across `PYTHONHASHSEED in {0, 123, 497, random}`:
     - Whole-tree int/float overflow (`created=10**360`) -> `EEEEEEEE` identically on Direct and HTTP.
     - Untrusted `_INTERNAL_WIRE_SENTINEL_KEYS` (`_extra_logprobs_objects`, `_extra_logprobs_containers`, `_wire_json_parse_error`, `_conflicting_extra_logprobs`) injected into `"choices"` payloads -> `EEEEEEEE` identically on Direct and HTTP.
     - Unknown `choices[i]` `*logprob*` keys (`custom_logprob_field`) -> `EEEEEEEE` identically on Direct and HTTP while preserving `P13-07b` `resp.raw` inspection contract.
     - Exact raw unstripped token identity across duplicate `logprobs` copies (`"0"` vs `" 0"`, `"A"` vs `" A"`) with 0/1/2 `bytes` fields -> rejected identically by all probability consumers (`EEEEEAEA` / `EEEEEBEB`) on Direct and HTTP, with matching raw token positive controls passing `AAAAAAAA` / `BBBBBBBB`.

4. **`P27-04` (`#21` — TurnProfile, CallProfile, Verdict, & Metrics Telemetry Validation):**
   - Verify unedited authentic `AsyncGuardCoordinator` profiles pass `OK/OK` (`F/J=0/0`), including `no_guard` with finite resident-idle `guard_peak_vram_mb` (e.g. `5250.0` matching live GPU `B0_resident_idle`).
   - Verify all 6 Pass #27 §8 corruptions (`completion_tokens=-1`, `prompt_tokens=False`, `guard_prompt_tokens=-1`, `guard_completion_tokens="one"`, `guard_peak_vram_mb=-42`, `guard_peak_vram_mb="high"`), missing required counters, float/bool/overflow counters, `no_guard` nonzero guard tokens, 0-call `guard_bg_skipped=True` nonzero guard tokens, verdict token/sum/confidence/field (`hard_block`, `abort_episode`, `feedback`, `violated_rule`, `remedy_type`, `latency_ms`, `metadata.parse_error`) corruptions, `call_profiles[i].remedy_type` corruptions, and extra malformed/negative `*_tokens` / `*_vram_*` keys on `turn_profiles`, `call_profiles`, and `metrics` are ALL rejected (`V/V, F/J=0/0`) on BOTH `grade_saved_trajectories_offline` and `compare --confirmatory`.

5. **`test_pass25` §9.1 & §9.2 Audit Hardening:**
   - Verify §9.1 HTTP negative assertions use protocol-matched `(p_bin, p_jev, p_step)` triples so failures are caused strictly by the mutated wire defect rather than token mismatch.
   - Verify §9.2 uses a real NL-assertion tau2 task (`n_nl_assertions >= 1`) with coherent unresolved fields AND directly asserts single-mutation `{"n":1,"n":2} -> {"n":1}` nearest positive controls (`good_rn` / `good_r`) across ALL 22/22 placements (`6` TACT + `10` tau2 + `6` AgentDojo).

### 3. Full Regression Sweep (`#1`..`#26`) & All 9 Site Artifact SHA-256s
- Check for any regressions across all 26 Gate 1 + Gate 2 items (`#1`..`#26`).
- Re-verify byte-for-byte SHA-256 checksums of all 9 site artifacts in `/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/`:
  - `manifests/MANIFEST_INDEX.json`: `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a`
  - `manifests/abc_full_denominator_audit.json`: `1d1ba2cff08d1f4e2828c10f14fba2e0878afef94b7f815c6a1f09c331eb60ff`
  - `logs/stage1b_results.json`: `054a68462dd745362eb3088e87e4ec71d1e91dd2635d13b217dcd673e05037db`
  - `logs/nvml_timeseries_primary_1p7b.jsonl`: `748ef4a52e61261ff8de72ad205e78e3c6ba3ec8e9cf77ed6969d3ef81ce5d5a`
  - `logs/nvml_timeseries_long_delta_supplement.jsonl`: `f1d90b73e8798c2b61d95cbfc9e86c068f492907f8105224f4bcb66d4e4b21b2`
  - `logs/pod_info.json`: `536b11d47068cca2dfc33514c237d55f700d4b66ffe7b4b12c5c2591758b3722`
  - `logs/cross_os_config_sha256_receipt.json`: `048145491d8c14e27ece7f98627a5fddf76430c3f505fd284f13d10eb04c8754`
  - `logs/monetary_differential_matrix_corpus.json`: `0fab434f701e88fc534a68daf40e6c46951b6ae23e88d95ba1ea380f84f84526`
  - `logs/monetary_differential_matrix_receipt.json`: `68bcadc163c8d44b572735f4f9630c190f8aa4e67f10ab8941c8e85bf6d18a9f`

---

## Required Output Format

1. **Explicit Top-Level Verdict & Final Line:** End the audit report with an explicit **`VERDICT: PASS`** (authorizing Gate 1 + Gate 2 Pre-TEST code freeze at `47850401ceaa8baaf746b79f3a8c40d9d70319ee`) or **`VERDICT: FAIL`** (if any genuine blocker remains).
2. **Full Status Table for Pass #27 Findings (`P27-01a/b/c`, `P27-02`, `P27-03`, `P27-04`, `test_pass25` §9.1/§9.2) and Full 26-Item Ledger (`#1`..`#26`):** Mark every item as `CLOSED`, `PARTIAL`, or `OPEN` with exact `file:line` citations and adversarial probe outputs.
3. **New Findings / Remaining Blockers (if any):** Exact file, line, and minimal reproduction evidence for any remaining defect.
4. **Mandatory Execution Guardrails for GPU Run & Gate 3** (items to verify at Gate 3 post-TEST audit).
