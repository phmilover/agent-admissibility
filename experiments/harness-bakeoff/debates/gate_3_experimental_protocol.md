# Decision Gate 3: Pre-Registration Experimental Protocol Audit

- **Date:** 2026-12-13
- **Proposer:** Antigravity (`@agy`)
- **Adversarial Reviewer:** Codex CLI · `gpt-6.3-astra` · `model_reasoning_effort="xhigh"` (`--sandbox read-only`)
- **Session:** `01a26c87-b959-7a80-9d57-f6b2539f38bf` (`gate_3_round1_astra.md`)
- **Verdict:** `BLOCK_WITH_CHANGES` → All 5 concrete fixes applied before running Experiments 1–4.

## Pre-Execution Fixes Applied
1. **Deferred Holdout Access (`harness/pipeline.py`):** Removed eager `self.inc_holdout` computation from `FalsificationPipeline.__init__()`; `sealed_holdout` is now untouched until `open_confirmatory_holdout()` after cohort freeze.
2. **Semantic Foil Oracle for T1/T3 (`harness/foils.py`):** Numeric vectors can no longer pass validation with opposite labels; ambiguous vectors are quarantined as `ADVISORY_ONLY`.
3. **Non-Circular Exp 2 Design:** Split traps into **Historical Regression Traps (A1)** vs **Novel Unseen Adversarial Traps (A2)** (not covered by Tier 1 built-in foils); evaluate all regimes with identical matched budgets and report discovery counts alongside FCR and objective holdout net gain.
4. **Honest Exploratory Labeling for T2/T3 & Retrospective Data:** Pre-register `T2` ($0.95^{38} = 0.142$) and `T3` ($2^{-4} = 0.0625$) as mathematically underpowered for 5% FWER confirmation (`EXPLORATORY`), and note prior inspection of `pragmatic-interp` datasets (`campaign/native` historical result = **0/9 errors across 6 families**).
5. **Exp 4 Bundled Intervention Labeling:** Label Arm (c) explicitly as a bundled intervention (`xhigh` effort + 2-round debate + live validated foil execution) vs Arm (b) (`low` effort, 1-round).

## Verbatim Artifacts
- Prompt: `experiments/harness-bakeoff/debates/gate_3_round1_prompt.md`
- `gpt-6.3-astra` Audit: `experiments/harness-bakeoff/debates/gate_3_round1_astra.md`
