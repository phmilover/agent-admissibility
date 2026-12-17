# Architecture Specification: `ASTRA-POPPER-GEPA` Mass Hypothesis Falsification & Discovery Harness

Version: 1.1 (Post-Gate-2 Approved with Blockers A–C Resolved) · Audited by: `gpt-6.3-astra` (`xhigh`).

## 1. Design Philosophy: Search Throughput vs. Confirmatory Validity

Scaling automated research to **~1,000 hypotheses/day** without confirming weak, overfitted, or buggy rules requires decoupling two fundamentally different regimes:
1. **Exploratory Falsification & Cohort Selection (Tiers 0–3, ~1,000 → $K \le 4\text{--}8$ finalists/day):** Ultra-fast CPU screening, deduplication, foil falsification, family-grouped Pareto selection, GEPA reflective mutation, and blinded cross-model adversarial code-audit debates (`gpt-6.3-astra`, `xhigh`). **No confirmatory Type-I error claim is made on reused development data.**
2. **Single-Use Confirmatory Verification (Tier 4, Frozen Cohort $K$):** Cryptographically sealed, family-disjoint holdout vault opened **once** per frozen finalist cohort using **cluster-aware Holm-adjusted Intersection–Union tests** and explicit attainability + power certification.

## 2. Explicit Boolean Polarity Contract (Gate 2 Catch)
- `T1_grounding_selective` & `T3_margin_debiasing`: candidate output `True` = **ALLOW** (`current` → `True`, `stale` → `False`).
- `T2_native_ru_admissibility`: candidate output `True` = **HOLD** (`error/premature` → `True`, `correct_call` → `False`).
- Every `TaskSpec` declares `output_polarity: Literal["allow", "hold"]`; internal metrics normalize every task to `(false_allow, false_hold)`.

## 3. Five-Tier Funnel Architecture

### Tier 0 — Formal Hypothesis Contract, Safety Linter & Two-Stage Deduplication
- **Input:** `HypothesisSpec` (`id`, `title`, `mechanism_family`, `causal_claim`, `features_used`, `incumbent_id`, `falsification_predicates`, `cost_passes`, `source_code`).
- **Static AST Safety & Anti-Cheat Linter (`harness/sandbox.py`):** Blocks file I/O, network, subprocess, `eval`/`exec`/`__import__`, global mutable cross-row caches, and row-index lookup tables.
- **Stage 0a — Exact Canonical AST Hard-Dedup (`harness/dedup.py`):** Strips comments/docstrings, canonicalizes pure local identifiers under identical execution dependencies; exact twins hard-deduplicated.
- **Stage 0b — 64-Probe Behavioral Clustering:** Evaluates remaining candidates on a 64-case stratified + boundary/foil probe set. Identical fingerprints are **clustered** (retaining simplest AST + up to 1 structurally distinct representative per mechanism family + 10% deterministic resurrection audit to measure empirical false-merge rate).

### Tier 1 — High-Speed Persistent Sandbox, Purity Verification & Foil Sieve
- **Persistent JSONL Batch Sandbox (`harness/sandbox.py`):** Spawns ONE persistent worker process per candidate streaming JSONL rows.
  - *2-Seed Permutation Invariance:* Run probe batch under 2 random permutations (`seed=101, 202`); order dependence → `PURITY_ORDER_VIOLATION`.
  - *Differential Fresh-Process Spot-Check:* Sample $k=8$ rows executed in isolated fresh subprocesses vs persistent batch worker; any mismatch → `PURITY_STATE_CONTAMINATION`.
- **Hard Foil & Sanity Anchors (`harness/foils.py`):** Polarity anchors (catches `run04`/`run06` sign inversions), negation/lexical foils (`"не беру"` vs `"беру"`), retention anchors (short confirmations without repeating the slot value).

### Tier 2 — Family-Grouped Multi-Slice Pareto Arena & Exploratory Sequential Sieve
- **Strict Split-Dev Separation (`EXPLORATORY`):** `Dev-Explore` feeds GEPA reflection; disjoint `Dev-Calibrate` screens candidates without leaking text traces.
- **Orthogonal Objective Vector:** `(family_target_catch, family_retention_safety, foil_robustness, -cost_passes)`.
- **Default Exploratory Selector:** Family-grouped cross-validated Pareto frontier with calibrated minimum family-discordant-win floor above strong incumbent.
- **Exact Fixed-Sample & Frozen-Batch e-Values (`harness/stats.py` — Blocker A Resolved):**
  - Valid Type-I / FDR control requires candidates to be **frozen prior** to observing the evaluation batch.
  - Fixed discrete mixtures computed in log-space (`logsumexp`) with explicit $D=0 / N=0 \implies E=1.0$, $0^0=1$, $0^H=0$ ($H>0$), $0 < \delta_{\max} < 1$:
    $$E_{\text{improve}}(W, L) = \sum_k \pi_k (2\theta_k)^W (2(1-\theta_k))^L, \quad E_{\text{retain}}(H, N_{\text{ret}}) = \sum_j \pi_j \left(\frac{\eta_j}{\delta_{\max}}\right)^H \left(\frac{1-\eta_j}{1-\delta_{\max}}\right)^{N_{\text{ret}} - H}$$
  - **Joint Intersection–Union e-Value:** $E_{\text{joint}} = \min(E_{\text{improve}}, E_{\text{retain}})$ submitted to **e-BH** ($k^* = \max\{k : e_{(k)} \ge M/(\alpha k)\}$).

### Tier 3 — GEPA Reflective Evolution + Blinded `gpt-6.3-astra` Adversarial Debate
- **GEPA Reflective Mutation (`harness/evolve.py`):** Actionable Side Information (ASI) strictly from `Dev-Explore` failure buckets + UCB1 bandit parent selection.
- **Mandatory Cross-Model Adversarial Debate (`harness/debate.py`, `codex exec -m gpt-6.3-astra -c 'model_reasoning_effort="xhigh"' --sandbox read-only`):**
  - Critic is **blinded** to candidate dev ranks/scores; audits Code-to-Claim Faithfulness and proposes adversarial counterfactual foils.
  - **Executable Oracle Validation Gate (Blocker B Resolved):** Strict per-task deterministic validators (`T1`: exact 7 fields, `logp <= 0`, finite `maxlogit`, strict `int` flags ∈ `{0,1}`, `ecs ∈ [-1,1]`, `pks ∈ [0, ln 2]`; `T2`: exact schema from whitelisted metamorphic templates/state transitions; `T3`: exact 6 finite margins, gold from keep/edit branch). Unvalidated foils are quarantined (`ADVISORY_ONLY`) and cannot veto.

### Tier 4 — Single-Use Family-Disjoint Confirmatory Holdout Vault
- Freeze entire finalist cohort ($K \le 4\text{--}8$, SHA-256) before opening `Sealed-Holdout`.
- Independent unit = **Dialogue Family** (cluster). Exact one-sided family sign test $p_{\text{efficacy}}^{(j)}$ + exact one-sided binomial non-inferiority test $p_{\text{retention}}^{(j)}$; Intersection–Union $p_{\text{claim}}^{(j)} = \max(p_{\text{efficacy}}^{(j)}, p_{\text{retention}}^{(j)})$; Holm-Bonferroni step-down across $K$ at campaign FWER $\alpha_{\text{FWER}}$.
- **Attainability vs Power Certificate (Blocker C Resolved):** Separately compute `is_attainable` and exact `power_at_alternative` at prespecified $(p_{\text{alt}}, \eta_{\text{alt}})$ before reporting `CONFIRMED` vs `UNDERPOWERED_EXPLORATORY_HOLDOUT`.
