# Decision Gate 1 — Round 2 Critique

**Verdict: `BLOCK_WITH_CHANGES`**

The revised architecture resolves the central adaptive-selection objection. Two remaining statistical requirements must be explicit before approval.

## 1. Tier 2 — Keep e-values as an experimental arm

Adopt **family-grouped cross-validated Pareto selection with minimum discordant-win floors** as the default. Include retention, net improvement, computational cost, and diversity across families.

Retain R3 as a blinded methodological ablation against R2 and Pareto selection. Compare transferable-mechanism recall, false promotions, and compute per successful finalist under identical budgets. Run this comparison on the controlled bake-off independently of the confirmatory vault.

Three reasons:

- Adaptive reuse can invalidate individual e-values. [Wang & Ramdas, Theorem 2](https://arxiv.org/pdf/2009.02824) permits dependence between valid e-values, without repairing invalid inputs.
- e-BH supplies a rejection threshold. The underlying e-values already determine ranking.
- The [Round 1 calculation](journal/2026-12-13.md#dg1) shows that a 93/96 baseline permits at most three corrective wins, bounding the proposed sign-betting e-value at 8. Even the least stringent ordinary e-BH threshold at 5% is 20.

Calibrate win floors against available improvement opportunities.

## 2. Remaining blockers

### A. Family-disjointness does not establish independence

Multiple paraphrases or counterfactuals from one family can produce correlated discordances. Ten perfectly correlated wins yield a naive one-sided exact McNemar \(p=0.000977\), despite representing one independent win (\(p=0.5\)). [Clustered matched-pair analysis](https://pubmed.ncbi.nlm.nih.gov/12872299/) addresses this distinction.

**Required change:** Freeze the independent sampling unit, estimand, family weighting, and valid cluster-aware efficacy and retention tests.

### B. Confirmatory feasibility remains unspecified

Freeze the retention margin, minimum meaningful efficacy, joint power target, and vault size before opening. For example, with \(K=4\), campaign FWER \(0.01\), and an absolute harm ceiling of 1%, even zero observed harms require 597 independent opportunities under an exact binomial test.

**Required change:** Use Holm-adjusted intersection–union p-values across finalists. Reserve e-BH for explicitly FDR-controlled claims. Prohibit vault reuse and unbudgeted retries.

## 3. Systems assessment

The revised safeguards are architecturally credible. Qualify “zero false merges” by requiring semantics-preserving canonicalization and identical execution dependencies. Purity spot-checks remain sampled evidence.

**Approve once A and B are incorporated into the architecture specification.**