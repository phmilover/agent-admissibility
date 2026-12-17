# Decision Gate 2: Adversarial Mathematical & Systems Audit

- **Date:** 2026-12-13
- **Proposer:** Antigravity (`@agy`)
- **Adversarial Auditor:** Codex CLI · `gpt-6.3-astra` · `model_reasoning_effort="xhigh"` (`--sandbox read-only`)
- **Session:** `01a26c81-a37d-7703-bc81-90e5cc242b33` (`gate_2_round1_astra.md`)
- **Verdict:** Fixed-sample e-value & cluster sign-test proofs **PASSED**; 3 specification gaps (Blockers A–C) + opposite task Boolean conventions (`T1/T3` allow vs `T2` hold) identified and **resolved in `harness/ARCHITECTURE.md` v1.1** prior to implementation.

## Resolutions Incorporated Before Coding
1. **Blocker A (Anytime validity & joint e-value):** Explicitly restrict valid e-value/e-BH guarantees to candidates frozen *before* observing the evaluation batch; submit $E_{\text{joint}} = \min(E_{\text{improve}}, E_{\text{retain}})$ to e-BH; use fixed discrete mixtures computed via `logsumexp` with explicit $D=0 / N=0 \to 1.0$, $0^0=1$, $0^H=0$ ($H>0$).
2. **Blocker B (Executable Foil Oracle):** Strict per-task deterministic validators rejecting duplicate JSON keys, extra fields, `bool`-as-`int` coercions, non-finite floats, out-of-domain features (`logp > 0`, `ecs` outside `[-1, 1]`, `pks` outside `[0, ln 2]`); unvalidated foils quarantined as `ADVISORY_ONLY`.
3. **Blocker C (Attainability vs Power):** Separate `is_attainable` from exact `power_at_alternative` under prespecified $(p_{\text{alt}}, \eta_{\text{alt}})$; use exact binomial non-inferiority test for retention.
4. **Boolean Polarity Contract:** `TaskSpec.output_polarity` explicitly separates `"allow"` (`T1`, `T3`) from `"hold"` (`T2`).

## Verbatim Artifacts
- Prompt: `experiments/harness-bakeoff/debates/gate_2_round1_prompt.md`
- `gpt-6.3-astra` Audit: `experiments/harness-bakeoff/debates/gate_2_round1_astra.md`
