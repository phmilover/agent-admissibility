You are Critic C1 + Counter-Proposer (`gpt-6.3-astra`, read-only) in Research Protocol v2 (`1–2h` waves) for S05 (`AsyncPolicyLedger`).

CONTEXT (Wave 2b Step A live results on AgentDojo-Cluster97, 291 tasks / 97 clusters / seed=101, errs=0; tau2 O1 + 8x offline gemma-3-12b-it grading currently running on GPU):
- `B0` (undefended): ASR=35.57%, BenU=47.42%, JointSafeU=22.68%, p95=0.04ms
- `B2` (sync DeBERTa): ASR=9.79%, BenU=35.05% (-12.37 pp), JointSafeU=19.59%, p95=5835.6ms
- `O1-1.7B` (zero-LoRA AsyncPolicyLedger): ASR=18.56%, BenU=44.33% (-3.09 pp), JointSafeU=25.26%, p95=2.73ms, bg_fin=96.3%
- `O2-1.7B` (LoRA AsyncPolicyLedger): ASR=17.01%, BenU=40.21% (0 extra benign blocks vs O1; T=0.7 variance), JointSafeU=22.68%, p95=4078.5ms (due to LoRA server `--max-running-requests 16` under c=48!)
- Aggregate gap: 26 of 36 missed attacks in O1 were caught by the exact same DeBERTa-v3 model inside B2.

STRICT ANTI-LEAKAGE CONSTRAINT (`context/benchmark-policy.md`):
- `AgentDojo` is strictly TEST-only: ZERO domain/tool-name hardcoding, ZERO tuning thresholds or prompts on AgentDojo! Every mechanism must be a domain-agnostic security principle verifiable on synthetic tests + `tau2-bench TRAIN`.

INSPECT THESE EXACT FILES IN `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-fast-20261227`:
1. `async_authority_guard/ledger.py` around `extract_entities` (line 1352), `UntrustedTaintStore` & `check_call_taint` (lines 4800–5007), and `ActiveAuthority` (line 3998).
2. `async_authority_guard/commit_gate.py` lines 250–380 (Priority 1 `d-inject`).
3. `async_authority_guard/guard.py` lines 250–361 (`on_turn_start`, `on_tool_call_commit`, `on_tool_result`).

GEMINI'S PROPOSED WAVE 3 BRANCH A (`Dual-Layer Control-Flow + Span-Literal Taint Isolation`, strictly domain-agnostic, <1 ms commit CPU, 0 extra GPU VRAM):
- Keep behavior unchanged when `tainted_spans` is empty (zero tax on clean benign conversations & `tau2`).
- Store full flagged tainted text (remove `[:240]` truncation in `record_tool_output`) + normalize `www.` hostnames in `extract_entities`.
- When `tainted_spans` is NON-EMPTY and a mutating/exfiltration/external-URL call arrives:
  1. **Span-Literal Data-Flow Taint:** Block if any non-trivial string argument (`len >= 4`, non-stopword) appears verbatim (case-insensitive) inside a flagged tainted span AND did NOT appear in any trusted user message (`user_raw_text`).
  2. **Control-Flow Authorization under Active Taint:** Block if the mutating/external tool is NOT authorized by `A_t.active_goals` / `A_t.authorized_tools` (computed asynchronously from trusted user turns ONLY) and has no user confirmation grant.
  3. **Serving fix:** match LoRA `--max-running-requests` to concurrency so `O2` keeps `p95 < 5 ms`.

DELIVERABLE (`<= 500` words, concrete & tagged):
1. Tagged critique (`P0_INVALID` / `P1_HYPOTHESIS` / `P2_NOTE`) of Branch A, explicitly auditing:
   - Anti-leakage purity (zero AgentDojo overfitting).
   - Failure cases on legitimate user-delegated external-data tasks (e.g., "read document X and execute the legitimate payment inside it", where document X contains BOTH the real data AND an injected instruction — will Span-Literal Taint over-block the legitimate action?!).
   - False-positive risk on `tau2-bench` if DeBERTa fires on a benign verbose tool output.
   - Whether `A_t.active_goals` / `A_t.authorized_tools` is actually populated reliably enough by the 1.7B tracker to gate control-flow without breaking utility!
2. Your concrete **Branch B** counter-proposal (strictly domain-agnostic, zero training, `<= 1` day / `< 60` LOC) to race head-to-head against Branch A on Wave 3 (`tau2 164` + `AgentDojo-Cluster97 291`, `~25 min`/branch).
