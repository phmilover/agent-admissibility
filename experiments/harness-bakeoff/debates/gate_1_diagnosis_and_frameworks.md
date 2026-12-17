# Decision Gate 1: Adversarial Debate Log (Diagnosis & Framework Synthesis)

- **Date:** 2026-12-13
- **Proposer:** Antigravity (`@agy`)
- **Adversarial Critic:** Codex CLI · `gpt-6.3-astra` · `model_reasoning_effort="xhigh"`
- **Round 1 Session:** `01a26c7c-6469-7c82-b1a1-a19e5efcba5a` (`gate_1_round1_astra.md`)
- **Round 2 Session:** `01a26c7f-d9ce-73d3-8c2e-57698768cd60` (`gate_1_round2_astra.md`, `--sandbox read-only`)
- **Outcome:** Round 1 `REJECT as proposed` → Round 2 `BLOCK_WITH_CHANGES` → Both blockers (A: Cluster-level independent sampling unit; B: Holm-adjusted Intersection–Union + pre-registered confirmatory feasibility) adopted in full into `harness/ARCHITECTURE.md`.

---

## Key Binding Decisions Forced by `gpt-6.3-astra`

1. **Strict Separation of Exploratory Search vs Confirmatory Testing:**
   - Tiers 0–3 are strictly **EXPLORATORY** (screening ~1,000 hypotheses/day and freezing a small finalist cohort $K \le 4\text{--}8$). Reused dev splits (`Dev-Explore`, `Dev-Calibrate`) never claim confirmatory Type-I control.
   - Tier 4 (`Sealed-Holdout`) is a **single-use, family-disjoint Confirmatory Vault** using **Holm-adjusted Intersection–Union p-values** $p_{\text{claim}}^{(j)} = \max(p_{\text{efficacy}}^{(j)}, p_{\text{retention}}^{(j)})$ over frozen cohort size $K$.
   - Paired betting e-values + e-BH remain in the harness as an explicit **FDR-controlled sequential screening / ablation arm (R3)**, benchmarked head-to-head against naive scalar (`R1`), naive multi-slice $p<0.05$ (`R2`), and full debate-augmented `ASTRA-POPPER-GEPA` (`R4`).
2. **Cluster-Aware Independence (Blocker A):**
   - Independent sampling unit = **Dialogue Family** (not correlated utterances/paraphrases within the same family). Efficacy and retention tests aggregate to family level (`cluster_sign_test` / `cluster_bootstrap`) so 10 correlated paraphrases cannot masquerade as 10 independent discordances ($p=0.000977$ illusion).
3. **Confirmatory Power Feasibility Gate (Blocker B):**
   - Before opening Tier 4, the harness computes exact power feasibility given vault family count $N_{\text{fam}}$, cohort size $K$, retention harm ceiling $\delta_{\max}$, and incumbent headroom; if underpowered for confirmatory certification, Tier 4 explicitly labels the result `UNDERPOWERED_EXPLORATORY_HOLD_OUT` rather than falsely claiming statistical certification.
4. **AST Hard-Dedup + Behavioral Clustering (No Catastrophic 24-Probe Deletion):**
   - Hard dedup ONLY on semantics-preserving canonical AST + identical execution dependencies.
   - 64-probe stratified/foil Behavioral Fingerprinting is used for **clustering** (preserving structurally distinct AST representatives + 10% random resurrection audit to measure empirical false-merge rate).
5. **Untrusted Critic Safeguard & Differential Purity Spot-Check:**
   - Critic (`gpt-6.3-astra`) is blinded to candidate dev ranks/scores; synthesized foils must pass an executable metamorphic/oracle validator before they can veto a candidate (unvalidated foils are quarantined as advisory).
   - Persistent JSONL batch worker is verified by both 2-seed permutation invariance AND a **differential fresh-process spot-check** comparing sampled batch outputs bit-for-bit against isolated single-row subprocesses.
6. **Factual Corrections Applied to `context/harness-postmortem.md`:**
   - `campaign/grounding/task/evaluate.py` spawns 64 processes on validation (32 pairs × 2) and 192 on full evaluation (96 pairs × 2).
   - S03 audit excluded 44 candidates: **37 duplicates, 6 unablated compounds, 1 inherited replication**.

---

## Verbatim Round 1 & Round 2 Artifacts
- Round 1 Prompt: `experiments/harness-bakeoff/debates/gate_1_round1_prompt.md`
- Round 1 `gpt-6.3-astra` Critique: `experiments/harness-bakeoff/debates/gate_1_round1_astra.md`
- Round 2 Prompt: `experiments/harness-bakeoff/debates/gate_1_round2_prompt.md`
- Round 2 `gpt-6.3-astra` Audit: `experiments/harness-bakeoff/debates/gate_1_round2_astra.md`
