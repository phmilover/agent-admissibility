# Decision Gate 1 — REJECT as proposed

The architecture confuses search throughput with scientific discovery throughput. Your binding constraint is **independent informative evidence per hypothesis**. Faster execution alone will amplify selection bias.

## 1. Statistical trap — mathematically possible, practically underpowered

For independent discordances, let \(W\) be candidate wins, \(L\) losses. Under the null \(P(\text{win}\mid\text{discordance, past})\leq0.5\), a valid fixed betting process is

\[
E=1.5^W\,0.5^L.
\]

For \(M=1000,\alpha=0.05\), the single-discovery threshold is 20,000.

| Discordances | Required wins | Power if true win probability = 75% |
|---:|---:|---:|
| 32 | 30 | 0.67% |
| 48 | 40 | 11.9% |
| 64 | 50 | 34.0% |

These are exact terminal binomial probabilities. The theoretical maximum is \(2^D\), so 15 perfect wins suffice with an all-in bet.

**Your actual situation is worse.** Against the 93/96 incumbent, even a perfect challenger has three available wins. Any conventional nonnegative one-sided sign bet yields \(E\leq8\). Discovery is impossible even at \(M=1\).

**Fix:** Move formal confirmation after independent exploratory selection. Freeze four finalists. For an illustrative 1% campaign-wide probability of any false confirmation, allocate 0.0025 per finalist. An [exact paired test](https://pmc.ncbi.nlm.nih.gov/articles/PMC3716987/) achieves 81.5% power with 51 independent discordances and a true 75% win probability.

Require simultaneous efficacy and retention tests using \(p_{\text{claim}}=\max(p_{\text{efficacy}},p_{\text{retention}})\). Certifying below 1% false holds with zero observed failures requires **597 independent confirmations** at this threshold.

FDR and probability of any false confirmation are different objectives.

## 2. Adaptive leakage — your vault leaks through decisions

Every promotion, rejection and ranking transmits information. Descendants inherit calibration feedback through ancestry.

[POPPER’s Assumption 2](https://arxiv.org/pdf/2502.09858) requires conditional validity given previous information. [e-BH](https://arxiv.org/pdf/2009.02824) tolerates dependence between valid e-values. It cannot repair invalid adaptive tests.

- Treat every reused development split as exploratory.
- Freeze the entire finalist cohort before releasing any confirmatory result.
- Consume fresh, family-disjoint evidence each subsequent campaign. Maintain a cumulative error budget.

SHA-256 proves integrity. It provides no statistical independence.

## 3. Fingerprinting — catastrophic false merges

Mechanisms differing on 1% of inputs collide on 24 IID probes with probability \(0.99^{24}=78.6\%\).

Use fingerprints for clustering. Preserve structurally distinct representatives, generate disagreement-seeking probes, and randomly resurrect discarded candidates to estimate false-merge rates.

Your S03 ledger actually reports **37 duplicates**, six unablated compounds and one inherited replication. The projected 65% elimination rate lacks evidence.

## 4. Debate — critics are untrusted generators

Mandatory debate risks correlated misconceptions and persuasive fabricated counterexamples.

Require executable world-state transitions, independently computed oracle labels and verified transformation preconditions. Quarantine ambiguous foils. Critics may propose tests, but only validated counterexamples can veto candidates. Blind critics to candidate rankings.

## 5. Overlooked systems and scientific failures

- **Incorrect performance baseline.** Grounding validation launches 64 processes per replication. The 192 launches belong to final evaluation. Benchmark end-to-end before claiming 500× acceleration.
- **State contamination.** Two permutations cannot establish purity. Differentially replay sampled batches against fresh-process execution, comparing individual outputs.
- **Wrong estimand.** Free generation produced zero stale matches across 96 test cases. Forced-choice discrimination establishes no demonstrated production benefit.
- **Missing harness evaluation.** Inject known nulls, sign inversions, memorization shortcuts and genuinely transferable mechanisms. Measure false confirmations, discovery recall and cost per independently replicated discovery.

**Recommendation:** Approve the exploratory engine. Block confirmatory deployment until the harness itself passes a blinded, ground-truth-controlled bakeoff.

[Verified calculations and repository evidence](journal/2026-12-13.md#dg1) · `d0f728e`