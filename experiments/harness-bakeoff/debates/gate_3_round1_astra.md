# Decision Gate 3 — Pre-Registration Audit

**Verdict: `BLOCK_WITH_CHANGES`**

The experimental design is promising, but five issues currently threaten the validity of its conclusions.

## 1. Exp 2 — Circularity and fairness

**High risk of benchmark construction bias.** Class A directly mirrors Tier 1’s predefined failure categories. Hidden labels alone cannot prevent this circularity.

Required fixes:

- **Independent challenge construction.** Freeze the harness first. Have an independent author construct unseen trap families without inspecting foil implementations. Report historical regression traps and novel adversarial traps separately.
- **Independent ground truth.** Class B duplicates inherit their underlying mechanism’s validity. Class C candidates are not necessarily false discoveries. Class D transferability requires independent evidence. Separate mechanism validity, duplication and candidate provenance.
- **Matched comparisons.** Freeze candidate order, selection budgets, tie-breaking, thresholds and metric denominators. Apply identical final evaluation criteria across regimes. Report discovery counts alongside FCR to expose trivial reject-all strategies.
- **Semantic foil validation.** `harness/foils.py:43–57,97–103` currently validates T1/T3 feature domains without establishing label correctness. The same input can pass validation with opposite labels. Require an independent semantic oracle before granting veto authority.

## 2. Exp 3 — Leakage and statistical validity

**Explore-only mutation traces are insufficient protection.**

- Calibration-based parent selection and counterexample repairs transmit adaptive feedback. Treat calibration as exploratory throughout evolution.
- `harness/pipeline.py:163–166` already executes the incumbent on holdout during initialization. Defer all holdout access until cohort freeze.
- `harness/benchmarks/loaders.py:169–182` constructs T2 family identifiers using split prefixes and proxy attributes. This cannot establish genuine family independence. Recover original family identifiers.
- Historical T1/T2 test results were already inspected. The native campaign’s `PROTOCOL.md` explicitly acknowledges prior exposure. Its `RESULTS.md` reports **0/9 errors across six families**, not nine families.

Freeze Exp 2 and Exp 3 jointly before opening shared evaluation data. Require fresh families for prospective confirmation.

## 3. Statistical feasibility — Additional blocker

At the registered 5% significance level, even perfect T3 performance yields minimum efficacy \(p=2^{-4}=0.0625\). T2 cannot establish 5% retention safety even granting 38 independent observations, since \(0.95^{38}=0.142\).

Both are **mathematically incapable of confirmation** under the current criteria. Expand independent samples or preregister these tasks as exploratory.

## Final disposition

**`BLOCK_WITH_CHANGES`** until the five validity issues above are resolved. Exp 1 may proceed independently. Exp 4 should describe its comparison as a bundled intervention because reasoning effort and debate rounds change simultaneously.