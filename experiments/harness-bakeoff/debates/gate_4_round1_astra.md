# Decision Gate 4 — Final Six-Axis Rigor Audit

**Verdict: `REVISE_CLAIMS`**

The experiments support an efficient exploratory screening pipeline and demonstrate useful adversarial falsification. Three publication-critical issues remain: undefined precision, compromised blinding, and unmatched throughput comparisons.

| Axis | Assessment | Required qualification |
|---|---|---|
| **1. Evidence–claim match** | 🔴 Critical | With zero promotions, FCR and precision are undefined (`0/0`). Report **zero observed false promotions among zero promotions**. Remove “high precision” and “FCR reduced to 0%.” Exp 3 provides no holdout-based error or recall estimate. |
| **2. Falsifiability** | 🟠 Revise | Preregister independent success criteria covering false promotions, genuine discovery yield, recall and computational budget. Require nonzero promotions before estimating precision. Present the two-lane policy as a proposed engineering design awaiting evaluation. |
| **3. Scope vs data size** | 🟠 Revise | Restrict Trojan detection to **8/8 constructed examples**. Retain retrospective labeling. Tier 4 certification is mathematically unattainable under the specified tests for T2 ($p_{\min}\geq0.95^{38}=0.142$) and T3 ($p_{\min}=2^{-4}=0.0625$), even before multiplicity correction. |
| **4. Coherence** | 🔴 Critical | Exp 2’s transferability criterion explicitly excludes A1/A2 by tag (`exp2_regime_bakeoff.py:469–473`). Both T2 A2 finalists otherwise satisfy its numerical criteria. Separate provenance, empirical holdout performance and mechanism validity. R1’s eight failures include `t1_d_08`, while `t3_c_05` succeeds. Correct the reported composition. |
| **5. Honesty of failures** | 🟠 Revise | Preserve the rejection of both Exp 2 positive finalists (conditional recall 0/2). Distinguish static findings from executed counterexamples. `t2_d_00` and `genuine_03` had all four foils quarantined. Exp 3’s JSON establishes zero T1 finalists but omits individual rejection reasons. |
| **6. Baseline fairness** | 🔴 Critical | `harness/debate.py:148–150` exposes IDs, titles and families containing `trojan`, `genuine` and shortcut descriptions. Withdraw full-blinding claims and rerun anonymously. Both debate arms execute foils but differ in effort, rounds and verdict logic. R2 implements $W>L$, without a significance threshold. |

### Publication-safe throughput claim

Exp 1 measured **150.50 seconds per 1,000 constructed T1 candidates** through Tier 2. The 15.65× comparison extrapolates ten legacy evaluations against a duplicate-rich screening workload. The 23,920/hour and ten-minute campaign figures are projections, excluding candidate generation and Tier 4. Report repeated matched-workload timings before claiming generalized acceleration.

**Release recommendation:** Publish as an exploratory engineering bake-off after these corrections. Reserve confirmatory effectiveness claims for independently blinded, adequately powered evaluation.