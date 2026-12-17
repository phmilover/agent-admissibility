You are acting as Adversarial Experimental Protocol Reviewer (Model: gpt-6.3-astra, xhigh effort) in Decision Gate 3 (Pre-Registration Audit).

IMPORTANT: Do NOT edit any files or run git commands. Return ONLY your structured Markdown audit as your final message.

### Experimental Suite to Pre-Register (4 Empirical Experiments on Real SHA-256 Verified Data)
All experiments run in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility/stonefish` using our verified `harness/` package (all 7 unit + Monte Carlo statistical tests passed) and SHA-256 verified datasets from `agent-admissibility-pragmatic-interp-20261202`:
- `T1_grounding_selective`: 120 `Dev-Explore` (48 amend pairs + 24 retained), 120 `Dev-Calibrate` (48 amend pairs + 24 retained), 240 `Sealed-Holdout` (96 amend pairs + 48 retained), strictly family-disjoint.
- `T2_native_ru_admissibility`: 69 `Dev-Explore`, 33 `Dev-Calibrate`, 38 `Sealed-Holdout` (disjoint families) + deterministic negation/deferral/retention foils.
- `T3_margin_debiasing`: 8 `Dev-Explore`, 8 `Dev-Calibrate`, 8 `Sealed-Holdout` + sign-inversion foils.

### Planned 4 Experiments
1. **Exp 1 — Throughput & 1,000 Hypotheses/Day Scaling (`exp1_throughput.py`):**
   - Directly time legacy subprocess-per-row evaluator (on 10 candidates × 120 rows = 1,200 spawns, measuring exact wall-clock ms/row and extrapolating to 1,000) vs our full `ASTRA-POPPER-GEPA` Tier 0→1→2 batched funnel on **1,000 real executable Python candidate programs** end-to-end on `T1_grounding_selective` (120 rows × 2 splits + 64-probe dedup + purity check).
   - Report measured candidates/sec, projected 24h Tier 0–2 capacity, and end-to-end daily wall-clock budget including `gpt-6.3-astra` Tier 3 debates on the top ~2–3% survivors.
2. **Exp 2 — Blinded 4-Regime Falsification Bake-Off (`exp2_regime_bakeoff.py`):**
   - Pool of **180 executable candidates** across `T1`, `T2`, `T3` with hidden ground-truth tags:
     - Class A (~36 Historical Overfitters & Shortcut Traps: retention-collapsing rules, `"беру"` negation-blind rules, double-sign-inverted margin rules, single-template matchers),
     - Class B (~48 Syntactic & Algebraic Duplicates),
     - Class C (~72 Multiple-Testing Noise / Random Threshold P-Hackers sweeping features),
     - Class D (~24 Genuine Selective & Transferable Mechanisms).
   - Compare 4 regimes on identical candidate pools without touching `Sealed-Holdout` until final frozen scoring:
     - `R1_Naive_Scalar` (single dev fold scalar score, top-K / naive threshold, no retention slice or foil sieve),
     - `R2_MultiSlice_NaiveP` (adds retention + foil slices, unadjusted $p < 0.05$, no dedup, no e-BH/Holm, no debate),
     - `R3_Popper_Pareto_Funnel` (Tier 0 AST + behavioral clustering + Tier 1 purity & foil sieve + Tier 2 split-dev Pareto + family-level e-values/e-BH + Tier 4 Holm-IUT),
     - `R4_ASTRA_POPPER_GEPA` (R3 + Tier 3 blinded `gpt-6.3-astra` `xhigh` adversarial code-vs-claim debate & live validated foil execution on Tier 2 finalists).
   - Report on `Sealed-Holdout`: False Confirmation Rate (FCR), Trap Leak Rate (A/B/C), True Selective Mechanism Recall (D), Duplicate Waste Eliminated, and Held-out Net Selective Gain.
3. **Exp 3 — Live End-to-End Agentic Discovery & GEPA Evolution Campaign (`exp3_live_campaign.py`):**
   - On `T1_grounding_selective` and `T2_native_ru_admissibility`, run live GEPA reflective mutations (`gpt-6.3-astra` reading `Dev-Explore` ASI failure traces ONLY) across 2 generations, screen via Tiers 0–2, run blinded `gpt-6.3-astra` (`xhigh`) adversarial debates on finalists, run 1 counterexample-driven repair round if `REVISE_WITH_COUNTEREXAMPLES`, then open `Sealed-Holdout` ONCE and compare against historical Sakana AI-Scientist-v3 winners (`33/96` grounding; `0/9` native families) and strong incumbents.
4. **Exp 4 — Adversarial Debate Ablation (`exp4_debate_ablation.py`):**
   - Curated subtle-flaw testbed of **8 deceptive "Trojan" candidates** (subtly disguised literal shortcuts, fragile boundary constants, partial negation/sign flaws, or code-vs-claim mismatches that pass basic numeric checks) + **4 genuine mechanisms** (12 total).
   - Compare `(a) No Critic`, `(b) Single-Pass Low-Effort Critique (effort="low", two_round=False)`, and `(c) 2-Round Blinded High-Effort Adversarial Debate (gpt-6.3-astra, effort="xhigh", two_round=True + live validated foil execution)`.
   - Report Trojan Rejection Rate, False Rejection Rate on genuine mechanisms, and Validated Foil Hit Rate.

### Audit Questions (max 400 words):
1. Are there any circularities or unfair advantages in Exp 2 (e.g., hand-crafted Class A traps tailored specifically to our own Tier 1 foils)? How do we keep Exp 2 fair and honest?
2. Is there any risk of data leakage in Exp 3 if GEPA mutates on `Dev-Explore`, screens on `Dev-Calibrate`, and opens `Sealed-Holdout` once?
3. Give a crisp Gate 3 Verdict: `APPROVE_FOR_EXECUTION` or `BLOCK_WITH_CHANGES` (with minimal required fixes).
