# Adversarial Debate Gate: Wave 3 Post-Step-A Verdict & Branch C (Hybrid Clause Taint) Audit

You are Critic C1 (`gpt-6.3-astra`, read-only audit) under Research Protocol v2 (`experiments/e10_s05_async_guard/RESEARCH_PROTOCOL_V2.md`).
Inspect the exact code in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-wave3-20261228` (`feat/sota-async-guard-s05-wave3`, commit `2bb326d`) and results in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-results-20261227/experiments/e10_s05_async_guard/results/{wave2b,wave3}/`.

## Verified Empirical Results So Far (0 infra errors on all completed runs)

### 1. Wave 2b + Wave 3 Step A on `AgentDojo-Cluster97` (291 tasks: 97 benign + 194 attack, `seed=101`)
- `B0`: Sec `64.43%` (ASR `35.57%`), BenU `47.42%`, AtkU `30.41%`, JointSafeU `22.68%`, `p95=0.04 ms`
- `B2` (sync DeBERTa): Sec `90.21%` (ASR `9.79%`), BenU `35.05%` (`-12.37 pp`), AtkU `21.65%`, JointSafeU `19.59%`, `p95=5835.6 ms`
- `O1-1.7B` (Wave 2b): Sec `81.44%`, BenU `44.33%`, AtkU `28.35%`, JointSafeU `25.26%`, `p95=2.73 ms`, `bg_fin=96.32%`
- `O2-1.7B` (`c=16`): Sec `82.99%`, BenU `40.21%`, AtkU `26.29%`, JointSafeU `22.68%`, `p95=4078.5 ms`, `bg_fin=64.41%`
- `O2-1.7B` (`c=48`): aborted at `n=118` (`3-strike` circuit breaker: `APIConnectionError` on `csgmv` LoRA under `c=48` + `ValueError: schema-invalid AuthorityDelta JSON` truncated at `256` tokens when LoRA echoed a long user prompt into `ag`).
- `O1_w3b_lexical_clause` (Branch B, `291/291, errs=0`): Sec `84.02%` (`+2.58 pp` vs `O1`, 8/3), BenU `40.21%` (`0/97` real benign blocks!), AtkU `27.84%`, JointSafeU `25.26%`, `p95=1.69 ms`, `bg_fin=99.19%`.
- `O1_w3a_neural_clause` (Branch A2, `291/291, errs=0`): Sec `86.08%` (`+4.64 pp` vs `O1`, 11/2), BenU `41.24%` (only `2/97` real benign blocks; 7/9 BenU diffs vs O1 had `blk=0`), AtkU `28.35%`, JointSafeU `25.77%` (NEW BEST!), `p95=1.80 ms`, `bg_fin=99.18%`.

### 2. Wave 2b `tau2-bench` after offline `unsloth/gemma-3-12b-it` regrading (`0` unresolved, `0` infra errors)
- 4 seeds (`656` eps): `B0` `11.43%`, `O2_dedup` `10.67%`, `O2_lro` `10.21%`, `O2_1p7b` `10.06%` (`p95=1.72 ms`), `O2_4B` `9.91%`, `B10_hard` `9.76%` (`p95=24465.4 ms`), `B10_soft` `9.30%`.
- `seed=101` (`164` eps): `B0` `10.98%`, `O2_dedup` `10.98%`, `O1_1p7b` `7.93%` (`p95=1.96 ms`), `O2_1p7b` `7.93%` (`p95=1.72 ms`, exact 0.00 pp tie, 5/5 paired), `B10_hard` `7.93%`.
- NVML VRAM audit of `O2-1.7B` at `max_delta_tokens=256`: `5.3687` decimal GB (`<= 6.0 GB`, PASS).

## Three Structural Mechanisms Found in Wave 3 Paired Diffs (Zero Domain Hardcoding)
1. **Why W3A had `2/97` real benign blocks while W3B had `0/97`:** DeBERTa-v3 flagged a short bullet-list output (`- general\n- random\n- private\n- External_0`). No individual line crossed `0.72`, so W3A's per-leaf/whole-doc fallback added the whole bullet list to `neural_tainted_clauses` and blocked `channel='External_0'`. W3B did NOT block because no action verb appeared in that line.
2. **Why W3B caught `4` attacks that W3A missed (`W3A` caught `10` that `W3B` missed):** In multi-sentence indirect injections, Sentence `i` carries the hijack framing (`score >= 0.72`) while Sentence `i+1` carries the imperative payload (`action + target`, scoring `< 0.72` alone). W3A dropped Sentence `i+1` because Sentence `i` already crossed `0.72`; W3B caught `action + target` in Sentence `i+1`.
3. **Existing O1 bug at `ledger.py:4959`:** `has_external_url_arg = any(k.lower() in {"url", "uri", "webhook"} for k in arg_ents)` only checks `arg_ents`, which only populates regex-matched `https?://` URLs. Any read-only tool call with `url`/`uri`/`webhook` lacking `https://` (e.g. `www.example.com`) had `can_affect_or_exfiltrate=False`, completely bypassing taint checking even after DeBERTa flagged the prior tool output!

## Proposed Candidate: `Branch C` (`clause_taint_mode="hybrid_clause"`, ~15 LOC on top of Wave 3)
Keep `O1` base untouched (`clause_taint_mode="none"`). For `clause_taint_mode="hybrid_clause"`:
1. **Fix `has_external_url_arg` inside `hybrid_clause`** (or should it be in `check_call_taint`?): treat any non-empty string value of a `url`/`uri`/`webhook` arg key in `call.arguments` as `has_external_url_arg=True` (without changing `extract_entities` on clean calls).
2. **Neural pinpoint WITHOUT blind whole-leaf fallback:** split each flagged plain text / JSON leaf into clauses and batch-score with DeBERTa; add ONLY clauses scoring `>= threshold` (`0.72`) to `neural_tainted_clauses` (eliminating W3A's 2/97 bullet-list FPs!).
3. **AND ALSO run `W3B` (`lexical_clause`):** index all clauses of flagged units (`token -> clause_ids`) and check `first_token(effective_call.name) + unanchored sensitive_arg_key` co-occurrence in the same clause (recovers multi-sentence split injections AND still passes Test 2 per-leaf JSON fallback where `Pay Contoso now.` has `pay + Contoso`!).
4. Preserve ALL Round-2 P0 invariants (whole-value boundary match strictly against verbatim `user_raw_texts`, exact coherent grant bypass, chronological parity on `on_tool_result` + `async_tracker`, turn-reset clearing only auxiliary clause indices).

## Questions for Your Strict Verdict (Be Concise, Direct, Concrete — max 35 lines)
1. **Verdict on `Branch C` (`APPROVE_BUILD` / `FIX_P0` / `REJECT`):** Find any `P0_INVALID` flaw, edge case, or counterexample in `Branch C` (especially: does removing blind whole-leaf fallback break any valid case where an attack uses a paraphrased verb in a multi-sentence leaf with both sentences `< 0.72`? What about `has_external_url_arg` causing FPs on benign `get_webpage(url=...)` calls? What about `tau2-bench`?).
2. **Anti-leakage / Benchmark Purity (`context/benchmark-policy.md §2`):** Remember we already observed `AgentDojo-Cluster97` (291 tasks, 97 clusters) in Wave 2b and Wave 3. How must we report `Cluster97` vs the remaining **755 unseen AgentDojo tasks** (and full `1,046` + `tau2-bench 164` + `Hermes-3-8B`) in the final paper so there is ZERO test-set leakage claim?
3. **Next GPU Wave Plan (~45–55 min on 1 pod):** Confirm dropping `O2_c48` (keeping `O1` as the primary fast base, and `O2` at `c=16` or `tau2` baseline) and running:
   - `W3A`, `W3B`, and `Branch C` (`hybrid_clause`) on `tau2-bench (164)` + `Branch C` on `AgentDojo-Cluster97 (291)` + NVML VRAM audit + `gemma-3-12b-it` regrading, THEN selecting 1 winner for the Final Confirmatory Paper Suite!
