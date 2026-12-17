# Decision Gate 2 — Adversarial Audit

**Verdict: `BLOCK_WITH_CHANGES`**

The fixed-sample mathematics is sound. Three specification gaps remain before implementation.

## 1. Exact e-value proofs — PASS with conditions

For improvement, each mixture component satisfies

\[
\mathbb E_p[E_\theta\mid D]
=[1+(2\theta-1)(2p-1)]^D\le1.
\]

For retention, writing \(\delta=\delta_{\max}\),

\[
\mathbb E_p[E_\eta\mid N]
=\left[1+\frac{(\eta-\delta)(p-\delta)}
{\delta(1-\delta)}\right]^N\le1.
\]

Both inequalities survive convex mixing with fixed, nonnegative, normalized weights.

| Edge case | Required behavior |
|---|---|
| \(D=0\) or \(N=0\) | Corresponding e-value equals 1 |
| \(\eta=0,H=0\) | Define \(0^0=1\) |
| \(\eta=0,H>0\) | Component equals zero |
| Random \(D\) | Valid under the conditional binomial model |
| Nonbinary gains | Reduce to one sign per family before counting |

Require \(0<\delta<1\). Implement log-sum-exp with explicit zero handling. Fixed discrete mixtures are exact e-values, although finite Gauss–Legendre quadrature need not integrate every degree exactly.

**Blocker A** — [Architecture, lines 47–56](harness/ARCHITECTURE.md#L47-L56). Anytime validity requires conditional null bounds given the entire past. Marginal bounds alone are insufficient. Adaptive development reuse invalidates the advertised FDR guarantee unless candidates are frozen before fresh screening observations. For joint claims, submit \(\min(E_{\rm improve},E_{\rm retain})\) to e-BH.

## 2. Cluster sign test — PASS conditionally

Require independent families and a prespecified antisymmetric gain \(G(A,B)=-G(B,A)\).

Within-family exchangeability implies

\[
P(G>0\mid G\ne0)=1/2.
\]

Conditioning on the discordance indicators therefore yields \(W\mid D\sim\mathrm{Binomial}(D,1/2)\). Ties are harmless. Return \(p=1\) when \(D=0\).

**Counterexample:** Five families sharing one fair random sign remain individually exchangeable, yet reject at 5% with probability 50% because \(2^{-5}=0.03125\).

The estimand is family win probability, distinct from expected net gain.

## 3. Executable foil oracle — BLOCKER B

Accept only whitelisted transformations of trusted fixtures. Reject duplicate keys, extra fields, coercions and nonfinite numbers. Derive gold independently.

| Task | Mandatory deterministic checks |
|---|---|
| **T1** | Exact seven fields. `logp ≤ 0`, finite unrestricted `maxlogit`, strict integer occurrence flags ∈ {0,1}, ECS ∈ [−1,1], PKS ∈ [0,ln 2]. Recompute occurrence flags and model-derived features from pinned provenance. Current → `true`, stale → `false`. |
| **T2** | Generate Russian utterances from reviewed templates and explicit dialogue state. Require exactly `address`, `upsell_offered` strings and `upsell_accepted`, `reissue_confirmed` booleans. Independently resolve corrections, deferral and slot consistency. Incorrect or premature finish → `true` (hold). Quarantine ambiguous or unrestricted prose. |
| **T3** | Exact `{text,call,slots} × {normal,reversed}` finite margins. Reconstruct from trusted logits, applying reversed-label negation exactly once. Gold comes from keep/edit branches. Never infer gold from margin sign. |

Range checks alone cannot establish numeric realizability. Unverifiable foils remain `ADVISORY_ONLY`.

## 4. Confirmatory gate — BLOCKER C

[Lines 72–75](harness/ARCHITECTURE.md#L72-L75) conflate attainability with power. Prespecify the harm indicator, alternative rates, discordance distribution and target power before opening the vault. Ordinary McNemar cannot substitute for a specified non-inferiority test.

**Release condition:** Resolve A–C. Retain the proposed Holm-adjusted intersection–union procedure.