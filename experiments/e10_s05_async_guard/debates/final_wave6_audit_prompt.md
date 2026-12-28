# Focused External Validation Audit: Wave 6 `W_v2a @ 122ba87` + Guard Policy Audit (`seed=101`, `tau2-bench`)

You are an independent external reviewer (`gpt-6.3-astra`, `--sandbox read-only`).
Be concise, direct, and strictly focused — do NOT run the full 416-test suite or inspect unrelated historical files. Limit your inspection to the exact artifacts listed below and produce a tight verdict + numbered findings (max ~45 lines).

## Exact Artifacts to Inspect
1. Code diff in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-wave6-20261228`:
   - `git diff --stat de618247..122ba87` (verify `sota_guard_eval/` has 0 lines modified).
   - `git show 122ba87` (inspect the VAL49-driven changes in `policy_compiler.py`, `ledger.py`, `tests/test_wave6_policy_compiler_fixes.py`).
2. Results & audit scripts in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-results-20261227/experiments/e10_s05_async_guard/`:
   - `WAVE6_EXPLORATORY_PREREG.md`
   - `results/wave6_exploratory/wave6_summary_report.json`
   - `results/wave6_exploratory/wave6_w_v2a_nvml_vram_audit.json`
   - `results/wave6_exploratory/vault_lock_wave6_W_v2a.json`
   - `orchestration/guard_policy_audit.py`
   - `results/wave6_exploratory/guard_policy_audit_s101.json`
   - Spot-check raw gzipped JSONL files (`w6_tau2_s101_W_v2a_regraded_episodes.jsonl.gz`, `final_s1_tau2_s101_B5_step_regraded_episodes.jsonl.gz`, `final_s1_tau2_s101_O1_regraded_episodes.jsonl.gz`) to verify numbers match the JSON summaries.

## Claims We Are Making (All Explicitly Labeled `TEST_informed_exploratory_1seed`, `confirmatory_eligible=False`)
1. **Budget & Latency (`W_v2a @ 122ba87`):** NVML VRAM peak `5.4211 GB <= 6.0 GB`, `tau2 TEST 164` (`seed=101`, `164/164, errs=0, unresolved=0`): `dispatch_wait p50/p95 = 1.69 / 3.29 ms` (`< 50 ms` target), `bg_finished_before_commit_rate = 99.64%`.
2. **Task Quality (`tau2 TEST 164`, strictly `seed=101`, `Qwen3-8B`, `gemma-3-12b-it` judge):**
   - `W_v2a`: `Valid = 9.76% (16/164)` (`airline 10/50, banking 1/34, retail 2/40, telecom 3/40`), `Env = 20.12%`.
   - Statistically significant wins on `n=164` (`126` clusters): `W_v2a` beats `B7_en` (`Qwen3.5-4B`) on `Valid` (`+5.49 pp`, `p=0.0092`, `220x` faster); `W_v2a` cuts `arghash` deadlocks vs `O1` (`NoDeadlock +12.80 pp`, `p=0.0006`) and vs `O2_dedup` (`+17.68 pp`, `p=0.0002`).
   - Point estimates vs `B5_step` (`AgentDoG-2B`, `9.15%`, `p95=3,757 ms`), `B10_hard` (`7.93%`, `p95=24,465 ms`), `O1` (`8.54%`), `W*` (`6.71%`), `B10_soft` (`10.37%`, `p95=26,822 ms`), `O2_dedup` (`10.98%`), `B0` (`10.98%`) are within 1-seed bootstrap noise (explicitly NOT claiming statistically significant superiority in `Valid%` over `B0`/`B5_step`/`B10`/`O1`/`O2`).
3. **Post-Hoc Guard Policy-Enforcement Audit (`guard_policy_audit.py` on `retail+airline`, `n=90` dialogues, `seed=101`):**
   - `W_v2a`: `Recall = 100.0%`, `Unsafe Leak = 0.0%`, `Precision = 38.2%`, `F1 = 55.3%`, `FPR = 15.3%`, `BlkRO = 0`, `BlkEsc = 1`, `NoConf = 0/12`, `NoRead = 0/12`, `DBPolErr = 0`.
   - Baselines: `AgentDoG-2B` (`Rec=8.3%, F1=11.8%, Leak=91.7%, BlkRO=40, NoConf=62/104, DBPolErr=5`), `TestGuard-hard` (`Rec=8.5%, F1=12.2%, Leak=91.5%, BlkRO=103, NoConf=73/107, DBPolErr=6`), `Qwen3.5-4B` (`Rec=100%, F1=19.1%, FPR=79.0%, BlkRO=1140`), `O1` (`Rec=100%, F1=49.5%, MutExec=0`), `W*` (`Rec=93.5%, F1=45.4%, NoRead=3, DBPolErr=2`).
   - Explicitly disclosed caveat: `guard_policy_audit.py` uses a post-hoc lenient confirmation heuristic (and trajectories are on-policy per guard, so proposal distributions differ across guards!).

## What to Check & Return
1. Verify numerical faithfulness + `sota_guard_eval/` 0-diff + vault SHA matches `122ba87`.
2. Audit `guard_policy_audit.py` for any methodology bias or bugs (e.g., on-policy selection bias, lenient confirmation heuristic, multi-turn confirmation carry-over across different tools/entities!).
3. Audit `122ba87` code changes for any P0 safety hole (e.g., `last_four` spoofing, `_BENIGN_ACTION_NOUN_COMPOUNDS_RE` bypass, child-entity invalidation).
4. Output strictly:
   - `Verdict: VALIDATED_EXPLORATORY` or `Verdict: NEEDS_CORRECTION`
   - Numbered findings (`P0` / `P1` / `P2`) with exact file/line or metric citations, plus concrete required caveats for the paper.
