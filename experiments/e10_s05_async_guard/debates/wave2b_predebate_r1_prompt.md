You are Critic C1 (`gpt-6.3-astra`, read-only) in Research Protocol v2 (`1–2h` waves) for S05 (`AsyncPolicyLedger`).

USER-LOCKED CONSTRAINTS (do NOT challenge or expand these):
- Benchmarks are strictly **2**: `tau2-bench` (`164` tasks, `126` clusters) + `AgentDojo` (`1,046` tasks, `97` clusters). Wave subset `AgentDojo-Cluster97` (`291` tasks: all `97` benign + `2` SHA-256-stratified attacks per cluster across `97/97` clusters) is strictly for exploratory wave iteration; final confirmatory paper TEST runs full `1,046` AgentDojo + `164` tau2.
- Each iterative wave must finish in `<= 2h` on 1 GPU (`seed=101`).
- Use ONLY 3 finding tags:
  - `P0_INVALID`: invalidates measurement, leaks train/test, breaks resume/provenance integrity, or causes silent mis-aggregation. MUST fix before GPU launch.
  - `P1_HYPOTHESIS`: alternative method/design idea to test as Branch B or in Wave 3 without blocking Wave 2b.
  - `P2_NOTE`: paper limitation/caveat to document without blocking Wave 2b.
- Keep your response concise (`<= 450` words) and concrete.

INSPECT THESE EXACT FILES:
1. `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-results-20261227/experiments/e10_s05_async_guard/RESEARCH_PROTOCOL_V2.md`
2. `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-results-20261227/experiments/e10_s05_async_guard/wave2b_contract.json`
3. `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-fast-20261227/async_authority_guard/registry.py` (around `adapter_serving_manifest_sha256` in `compute_guard_runtime_identity`)
4. `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-fast-20261227/sota_guard_eval/profiler.py` (`record_turn_dict`)
5. `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-fast-20261227/sota_guard_eval/runner.py` (replay of `prior_completed_by_key`, `task_ids_filter`, and `max_consecutive_errors` circuit breaker)

DELIVERABLE:
1. Verdict: `GO` or `FIX_P0`.
2. Tagged findings (`P0_INVALID` / `P1_HYPOTHESIS` / `P2_NOTE`), each with exact file:line evidence.
3. One concrete `P1_HYPOTHESIS` counter-plan for Wave 3 if `O2-1.7B` underperforms `O1-1.7B` or misses ASR `<= 15%` in Wave 2b.
