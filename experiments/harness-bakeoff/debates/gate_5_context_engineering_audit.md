# Decision Gate 5: Adversarial Context & Harness Engineering Audit

- **Date:** 2026-12-13
- **Proposer:** Antigravity (`@agy`)
- **Adversarial Auditor:** Codex CLI · `gpt-6.3-astra` · `model_reasoning_effort="xhigh"` (`--sandbox read-only`)
- **Session:** `01a26f23-859b-7ab3-989d-db5992b8bb69` (`gate_5_round1_astra.md`)
- **Verdict:** `REVISE_BEFORE_COMMIT` → All P0 and P1 findings fixed and covered by behavioral tests in `tests/test_harness.py`.

## Fixes Applied After Gate 5 Audit
1. **P0 — `harness/pipeline.py` Confirmatory Holdout Guard:** `open_confirmatory_holdout()` now explicitly rejects unapproved/non-debated finalists (`outcome.passed` + `PASS_TO_HOLDOUT`), enforces single-use both in-memory (`_holdout_opened`) and via optional `vault_lock_path`, freezes the cohort SHA-256 manifest, and computes preflight `confirmatory_feasibility()` *before* evaluating `sealed_holdout`.
2. **P0 — Behavioral Tests vs Substring Inspection (`tests/test_harness.py`):** Added live behavioral mock-capture test verifying rendered Round 1 & Round 2 prompts strip `hypothesis_id`, `title`, and `mechanism_family` and pass `--sandbox read-only`, plus live `open_confirmatory_holdout()` rejection and lock tests.
3. **P1 — `harness/sandbox.py` AST Allowlist Hardening:** Switched from import denylist to strict `ALLOWED_IMPORTS` (`math, re, typing, collections, itertools, functools, statistics`), enforced single top-level `def predict`, rejected mutable default arguments and module-level mutable container mutations regardless of variable casing.
4. **P1 — `harness/foils.py` & `harness/examples/golden_t2_ru_guard.json`:** Enforced strict mutual exclusivity on `T2` unoffered `upsell_accepted=True` and upgraded `golden_t2_ru_guard.json` to normalize whitespace, enforce `\b` word boundaries, handle `"позднее"`, `"не буду брать"`, `"МНЕ НУЖНА УСЛУГА START"`, and service-scoped `"Start беру, страховку не надо"`. Covered all counterexamples + `T1` paired `logp=-2` and boundary checks in `tests/test_harness.py`.
5. **P1 — Policy & Parity Cleanups:** Added S01 independence exception to `prompts/kickoff-*.md` (removing repeated summaries), corrected speedup qualification in `decisions.md` (`15,65×`), added `harness/GEMINI.md` symlink parity, qualified `[AGENT-FAIL]` vs `[AGENT-HINT]` in `context/agentic-engineering.md`, and anonymized `antipattern_trojan_unused_pks.json` with semantic verification in `scripts/doctor.py`.

## Verbatim Artifacts
- Prompt: `experiments/harness-bakeoff/debates/gate_5_round1_prompt.md`
- `gpt-6.3-astra` Audit: `experiments/harness-bakeoff/debates/gate_5_round1_astra.md`
