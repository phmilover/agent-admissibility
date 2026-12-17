# Decision Gate 4: Final Six-Axis Rigor Audit

- **Date:** 2026-12-13
- **Proposer:** Antigravity (`@agy`)
- **Adversarial Auditor:** Codex CLI · `gpt-6.3-astra` · `model_reasoning_effort="xhigh"` (`--sandbox read-only`)
- **Session:** `01a26c9b-26ba-7cd1-9c48-5072a6706c12` (`gate_4_round1_astra.md`)
- **Verdict:** `REVISE_CLAIMS` → All 6 axis qualifications and blinding patch applied in `harness/debate.py` and `experiments/E01-harness-bakeoff.md`.

## Corrections Applied After Gate 4 Audit
1. **Undefined Precision / FCR (`0/0`):** Removed `"FCR reduced to 0%"` and `"high precision"` for `R4` and Exp 3; reported exact counts (`0 observed false promotions among 0 promotions`, conditional recall `0/2` on Exp 2 Tier-2 positives).
2. **Blinding Patch (`harness/debate.py`):** Fixed ID/title/family leakage (`spec.hypothesis_id`, `spec.title`, `spec.mechanism_family` are now stripped and replaced by `cand_<sha256[:8]>` before sending to the critic). Disclosed honestly in `E01-harness-bakeoff.md` that Exp 2 and Exp 4 ran prior to this anonymization patch (score-blinded, not ID-blinded).
3. **Coherence & Provenance Separation:** Explicitly separated candidate provenance (`A1/A2/B/C/D`), empirical holdout performance (noting `t2_a2_00` and `t2_a2_01` passed numerical holdout criteria while failing mechanism faithfulness, `t1_d_08` failed retention, `t3_c_05` passed numerically), and static vs foil-executed rejections (`t2_d_00` and `genuine_03` had 4/4 foils quarantined).
4. **Honest R2 Naming & Throughput Qualification:** Documented that `R2` filtered on $W > L$ without a $p < 0.05$ cutoff; qualified Exp 1's `15.65×` ratio as comparing 10 extrapolated legacy evaluations against a duplicate-rich (76.5%) screening workload, and `23,920/h` / `~10 min` as projections excluding candidate generation and Tier 4.
5. **Exploratory Scope & Two-Lane Policy:** Retained retrospective/exploratory labeling for `T1`/`T2`/`T3` (`T2`: $p_{\min} \ge 0.142$, `T3`: $p_{\min} = 0.0625$); framed the two-lane promotion policy strictly as a proposed engineering design awaiting prospective evaluation.

## Verbatim Artifacts
- Prompt: `experiments/harness-bakeoff/debates/gate_4_round1_prompt.md`
- `gpt-6.3-astra` Audit: `experiments/harness-bakeoff/debates/gate_4_round1_astra.md`
