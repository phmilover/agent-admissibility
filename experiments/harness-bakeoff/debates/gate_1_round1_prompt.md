You are acting as an Adversarial Scientific & Systems Critic (Model: gpt-6.3-astra, xhigh effort) in Decision Gate 1 of our research project `agent-admissibility`.

Your job is NOT to agree with us. Your job is to ruthlessly attack our diagnosis, expose hidden flaws, statistical traps, systems bottlenecks, and false assumptions, and propose stronger alternatives.

### Context
We are solving why our past automated hypothesis campaigns (S02, S03 with 164 candidates, and 36 waves of `pragmatic-interp` with Sakana AI-Scientist-v3) were slow and frequently confirmed weak/overfitted/buggy hypotheses, and how to build a harness that scales to ~1,000 hypotheses/day with near-zero False Confirmation Rate (FCR).

### Our Diagnosis (from `context/harness-postmortem.md`)
1. Subprocess-per-row evaluation (`campaign/grounding/task/evaluate.py` spawns 192 python processes/candidate) causes 300x-500x slowdown.
2. Missing selective retention slice caused `93/96` amendment classifiers to block `82/96 (85.4%)` valid retained confirmations (`experiments/retained-grounding`).
3. Tiny validation folds (`N=33`, only 5 errors in `campaign/native/task/evaluate.py`) + no negation foils let a rule matching `"беру"` inside `"не беру"` win dev (`2/5`) and fail heldout (`0/9`, `4/91` prospective, `0/138` argument errors).
4. Single-template/literal-phrase overfitting (`62/94` all on 1 literal string; `22/22` on one payment template vs `17/32` semantic controls).
5. 27% duplicate candidate waste (`44/164` in S03) + silent double-sign-inversion bugs (`run04`/`run06`).
6. Uncorrected multiple testing + missing strong cheap baselines (normalized lexical+logits, `E03b`, `056`).

### Our Proposed Synthesis (`ASTRA-POPPER-GEPA`)
We propose a 5-tier funnel combining:
- **Tier 0 (OpenEvolve/ShinkaEvolve-inspired):** AST canonicalization + 24-probe Behavioral Fingerprint deduplication (1,000 -> ~350/day).
- **Tier 1 (Metamorphic/Foil Sieve):** Fast persistent JSONL batch sandbox + 2-seed permutation invariance + polarity/negation/retention anchor foils (~350 -> ~100/day).
- **Tier 2 (POPPER + GEPA):** Split-Dev (`Dev-Explore` for reflection; isolated `Dev-Calibrate` for statistics) + Multi-slice Pareto frontier (`S_target x S_retain x S_foil x Cost`) + Paired betting e-values against strong incumbent + e-BH FDR control across all $M$ hypotheses (~100 -> ~15-25/day).
- **Tier 3 (GEPA + AI Co-Scientist Cross-Model Debate):** Reflective mutation using `Dev-Explore` ASI failure traces + mandatory 2-round cross-model adversarial debate with `gpt-6.3-astra` (`xhigh` effort) doing code-vs-claim audit and dynamic counterfactual foil synthesis (~15-25 -> ~2-4/day).
- **Tier 4 (AI-Scientist-v3 Sealed Vault):** SHA-256 locked `Sealed-Holdout` opened once per frozen finalist.

### Attack Questions (Answer with concrete, technical precision, max 600 words):
1. **Statistical / e-BH Trap:** Where can e-BH + paired betting e-values fail or lose all power on our actual sample sizes (e.g., `Dev-Calibrate` of 32–64 pairs per task) when $M = 1,000$? If $M=1,000$ and $\alpha=0.05$, e-BH requires $e \ge 20,000$ for a single discovery! Can 48–64 discordant pairs mathematically EVER produce $e \ge 20,000$, or will e-BH cause 0% recall (total paralysis)? Propose the exact mathematical fix (e.g., how to count $M$ across funnel tiers, adaptive e-value calibration, or power-aware funnel budgeting).
2. **Adaptive Overfitting / Leakage Trap:** If GEPA evolves candidates on `Dev-Explore` and repeatedly tests descendants on `Dev-Calibrate`, doesn't `Dev-Calibrate` STILL leak via selection feedback (even if raw `Dev-Calibrate` rows aren't shown to the LLM)?
3. **Behavioral Fingerprinting Trap:** What can go wrong with 24-probe deduplication? Could two mechanisms with different generalization properties look identical on 24 probes, causing us to discard the generalizable one?
4. **Debate Sycophancy & Dynamic Foil Hallucination Trap:** What fails when an LLM critic (`gpt-6.3-astra`) synthesizes counterfactual foils on the fly? How do we guarantee the critic doesn't reject a valid mechanism with an invalid/mislabeled synthetic foil?
5. **What did we miss** from existing frameworks or systems design?
