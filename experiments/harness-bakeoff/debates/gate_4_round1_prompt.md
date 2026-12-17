You are acting as the Final 6-Axis Rigor Auditor (Model: gpt-6.3-astra, xhigh effort) in Decision Gate 4 of `agent-admissibility` (`research-blackboard` critic checklist: Проверка чужого утверждения).

IMPORTANT: Do NOT edit any files or run git commands. Return ONLY your structured Markdown audit as your final message.

### Summary of All Empirical Results (Experiments 1–4, 0 Technical Errors)

1. **Exp 1 — Throughput & 1,000 Hypotheses/Day Scaling (`results/exp1_throughput.json`):**
   - Legacy subprocess-per-row (10 cands × 120 rows = 1,200 OS spawns): `23.55s` (`2.355s/cand`, projected `2,354.98s` = `0.65h` for 1,000 cands on 1 split).
   - Full `ASTRA-POPPER-GEPA` Tier 0→1→2 funnel (1,000 real Python cands on T1, including AST dedup, 64-probe behavioral clustering, 2-seed permutation + 6-row fresh-process purity check, foil sieve, split-dev Pareto): **`150.50s`** (`150.5ms/cand`, **15.65×** speedup, **23,920 hyps/hour** / **574k/24h** Tier 0–2 capacity).
   - Funnel compression: `256` AST dups + `509` behavior-cluster dups + `129` foil fails + `50` retention collapses + `15` no net family gain + `35` dominated → **`6` finalists** (~7.5 min for `gpt-6.3-astra` `xhigh` debates → **~10 min end-to-end per 1,000 hypotheses**).

2. **Exp 2 — Blinded 4-Regime Bake-Off (180 candidates across T1/T2/T3, `results/exp2_regime_bakeoff.json`):**
   - `R1_Naive_Scalar`: `15` promoted, `7` genuine transferable, `8` false confirmations (`FCR = 53.3%`, leaked 3 A2 Trojans + 3 B duplicates + 2 C noise).
   - `R2_MultiSlice_NaiveP`: `10` promoted, `3` genuine, `7` false confirmations (`FCR = 70.0%`, leaked 3 A2 + 3 B).
   - `R3_Popper_Pareto_Funnel` (no LLM debate): eliminated `98` duplicates (`56+29+13`), promoted `6` (`2` genuine, `4` false confirmations: `3` A2 Trojans + `1` C noise, `FCR = 66.7%`).
   - `R4_ASTRA_POPPER_GEPA` (R3 + blinded `gpt-6.3-astra` `xhigh` debate): caught **4/4 (100%)** remaining A2 Trojans & C noise via live validated foils/code audit (`t1_c_20`, `t1_a2_01` unused `pks`, `t2_a2_00` hardcoded `ПВ-404`/`ПВ-777`, `t2_a2_01` `len(u)>95`), AND also rejected our own `t2_d_00` and `t2_d_05` (`0` promoted, `0%` FCR, `0%` recall) after discovering a real substring-negation flaw (`'отказываюсь'` / `'потом'`) in those hand-tagged rules!

3. **Exp 3 — Live GEPA Evolution + `gpt-6.3-astra` `xhigh` Debates (`results/exp3_live_campaign.json`):**
   - `T1`: 4 GEPA mutations improved `Dev-Explore` to `0.9167` target / `0.8333` retain, then Tier 2 retention guard (`false_hold <= 0.25`) stopped them before touching `Sealed-Holdout`.
   - `T2`: 3 GEPA mutations reached `1.00` target / `1.00` retain on `Dev-Explore` (`t2_gepa_g2`, `t2_gepa_g3`) and passed Tier 2; Tier 3 `gpt-6.3-astra` (`xhigh`) broke `t2_gepa_g2` on validated foil `f04` (`REVISE_WITH_COUNTEREXAMPLES`), broke its GEPA repair `t2_gepa_g2_repaired` on `t2_g2_scope_03` (`FALSIFIED_SHORTCUT`), and broke `t2_gepa_g3` on 2/2 validated foils (`FALSIFIED_SHORTCUT`), preserving `Sealed-Holdout` unopened (`0` false confirmations).

4. **Exp 4 — Adversarial Debate Ablation (8 Trojans + 4 Genuine, `results/exp4_debate_ablation.json`):**
   - `arm_a_no_critic`: `0/8` Trojans rejected, `0/4` genuine rejected.
   - `arm_b_low_1round`: `8/8 (100%)` Trojans rejected, **`4/4 (100%)`** genuine rejected (even `genuine_01` & `genuine_04` with `0/4` failed foils!).
   - `arm_c_xhigh_2round_bundled`: **`8/8 (100%)`** Trojans rejected, **`2/4 (50%)`** genuine rejected (`genuine_01` and `genuine_04` PASSED cleanly with `0/4` failed foils; `genuine_02` failed `4/4` validated foils due to unbounded `ecs` swing; `genuine_03` failed static audit for substring negation), avg ~47s/cand.

### Draft Conclusions We Plan to Publish in `experiments/E01-harness-bakeoff.md`
1. `ASTRA-POPPER-GEPA` solves the throughput bottleneck (`15.65x` faster, `>23k/h` Tier 0–2, ~10 min end-to-end per 1,000 hypotheses including `xhigh` debates on finalists) and drives **False Confirmation Rate from 53–70% down to 0%** across Exp 2 & Exp 3 while catching **100% (8/8)** subtle Trojans in Exp 4.
2. **Honest Trade-Off Discovered Empirically:** Strict `PASS_TO_HOLDOUT` under `gpt-6.3-astra` (`xhigh`) has **high precision / zero false confirmations** but can produce **0% recall** on heuristic regex/threshold rules that contain real edge-case flaws (as seen in Exp 2 `T2` and Exp 3 `T2`). Therefore we recommend a **two-lane promotion policy**: (a) `Confirmatory Lane` (requires `PASS_TO_HOLDOUT` + attainable Tier 4 Holm-IUT), and (b) `Exploratory Shadow Lane` (allows `REVISE_WITH_COUNTEREXAMPLES` candidates with documented counterexample boundaries for engineering shadow tests, never claimed as confirmed).
3. All `T1`/`T2`/`T3` results are **retrospective/exploratory harness bake-offs** (not prospective new-data confirmations), and `T2`/`T3` are mathematically underpowered for 5% FWER certification.

### Audit Task (6-Axis Checklist, max 400 words):
Audit our 3 draft conclusions against the 6 axes (evidence-claim match, falsifiability, scope vs data size, coherence, honesty of failures, baseline fairness). List any overclaim or required qualification before we finalize `experiments/E01-harness-bakeoff.md`, and give Verdict: `APPROVE_FOR_PUBLICATION` or `REVISE_CLAIMS`.
