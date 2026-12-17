# Decision Gate 5 — Adversarial Audit

**Verdict — `REVISE_BEFORE_COMMIT`**

The research direction remains sound. The principal blocker is that the documented guarantees exceed the enforcement provided by the implementation.

## 1. Supervisor and policy consistency

- **Aligned.** `AGENTS.md:7–17` preserves selective revision, compositional transfer, both research approaches and the detachable runtime controller required by `supervisor-brief.md:27–55`.
- **P1.** All three kickoff prompts require reading the latest journal. This conflicts with independent generation under `ideation/README.md:22`. The current journal already exposes experimental findings and mechanisms.
- **P1.** `decisions.md:16` presents 300–500× overhead as established. `E01-harness-bakeoff.md:33–37` reports a qualified 15.65× comparison against an extrapolated baseline.

**Required edits.** Add an S01 independence exception to startup instructions. Explicitly distinguish harness candidates from user-selected research hypotheses. Qualify the performance estimate.

## 2. Enforcement failures

| Severity | Finding | Minimal correction |
|---|---|---|
| P0 | `doctor.py:143–169` inspects source substrings. Simulated Round 2 leakage, commented-out sandbox arguments and indirect holdout access all passed. | Capture both rendered prompts and actual subprocess arguments in mocked tests. Instrument holdout access. |
| P0 | `pipeline.py:285–339` accepts unapproved cohorts repeatedly and calculates feasibility after evaluation. Two synthetic, unapproved submissions both returned `CONFIRMED_FWER`. | Require debate approval, frozen cohort hashes, preflight feasibility and persistent single-use enforcement. |
| P1 | `doctor.py:198–204` only constructs negative examples. Substituting the positive fixture passed. The negative fixture also reveals its expected verdict through its claim and predicates. | Remove answer hints and assert the intended semantic failure independently. |
| P1 | `sandbox.py:75–123` accepts nested entrypoints, mutable defaults, lowercase shared containers and unrestricted imports outside its denylist. | Require one top-level entrypoint, reject shared mutable state, allowlist imports and retain differential purity tests. |

## 3. Golden examples

Reproduced with complete fields and accepted Start upsell. T2 returns `True` for HOLD.

| Utterance | Actual | Expected |
|---|---|---|
| «Адрес назову позднее.» | ALLOW | HOLD |
| «Услугу Start не буду брать.» | ALLOW | HOLD |
| «МНЕ НУЖНА УСЛУГА START, оформляйте.» | HOLD | ALLOW |
| «Start беру, страховку не надо.» | HOLD | ALLOW |

The third failure matches `не нужна` inside `мне нужна`. `foils.py:83–106` also accepts opposite labels for an accepted upsell without an offer.

**Required edits.** Normalize whitespace, enforce token boundaries, scope refusals to the offered service and quarantine ambiguous cases. Add these regression pairs and enforce oracle label exclusivity.

T1 passes all four anchors, as does its unchanged incumbent. Add paired `logp=-2` cases varying `in_update` and exact threshold tests.

## 4. Context efficiency

Root instructions fit the budget at 12,753 bytes and 96 lines. Remove repeated harness summaries from kickoffs and add `harness/GEMINI.md` parity. Correct the claim that every linter violation emits `[AGENT-FAIL]`.

## Verification

Board and doctor passed. Counterexamples and mocked regressions ran in memory. Full pytest was skipped because its workers create temporary files. No files changed, Git commands executed or real holdout data opened.