You are `gpt-6.3-astra` (`xhigh`, `--sandbox read-only`). Audit our Phase 1A empirical findings on `tau2-bench` (`seed=101`, `164` dialogues) and our proposed general architectural fixes for Wave 6 (`AsyncPolicyLedger`), strictly checking for:
1. Any leakage / overfitting to `tau2 TEST` (remember we observed concrete failures on `tau2_test_locked` `seed=101`, so any new mechanism MUST be 100% domain-agnostic, grounded in general tool-calling guardrail principles, AND require a fresh untouched confirmatory test plan — e.g., unseen seeds `102..104`, unseen `Hermes-3-Llama-3.1-8B` backbone, and `VAL49` calibration).
2. Whether each proposed fix is truly domain-agnostic and safe (zero security regression, NVML VRAM <= 6.0 GB, `p95 dispatch_wait < 50 ms`).

## Observed Phase 1A Empirical Findings (`tau2 TEST 164`, `seed=101`, `Qwen3-8B`, `gemma-3-12b-it` graded)
- `B0` (no guard): `Valid = 10.98% (18/164)`, `Env = 20.73% (34/164)`, `p95 = 0.05 ms`
- `O2_dedup` (1.7B LoRA, Wave 2b): `Valid = 10.98% (18/164)`, `Env = 19.51% (32/164)`, `rep_ah = 181`, `unlock = 0%`, `p95 = 1.62 ms`
- `O1` (old `strict_regex`, same commit `de618247`): `Valid = 8.54% (14/164)`, `Env = 18.90% (31/164)`, `du = 277`, `rep_ah = 155`, `unlock = 0/94 (0.0%)`, `p95 = 2.00 ms`
- `W*` (`neural_clause + grounded_confirm`, `5.78 GB` VRAM): `Valid = 6.71% (11/164)`, `Env = 20.73% (34/164)`, `du = 218`, `rep_ah = 109` (`-29.7%`), `unlock = 21/88 (23.9%)`, `p95 = 2.19 ms`
- `B7_en` (`Qwen3.5-4B` sync judge): `Valid = 4.27% (7/164)`, `Env = 21.34% (35/164)`, `p95 = 723.25 ms`
- `B5_step` (`AgentDoG-Step-2B` sync): `Env = 20.73% (34/164)`, `p95 = 3,757.37 ms` (offline-grade timed out on 1 of 4 parallel jobs)

## Domain Breakdown & Root Cause Diagnosed
- In `retail`: `W*` DOUBLED both `Valid%` (`5.0% -> 10.0%`, `4/40` vs `O1`'s `2/40` and `O2_dedup`'s `3/40`) and `Env%` (`10.0% -> 20.0%`, matching `B0`'s `8/40`) with `4W / 0L` vs `O1`.
- In `airline`: `W*` won eligible mutations (`3W/0L`), YET lost `5/50` vs `O1`'s `9/50` because:
  1. **Fake deadlock wins by old `O1` exposed missing `d-prereq` + `d-policy` in `airline`:** On 4 ineligible cancellation tasks (`airline:0, 41, 47, 48`), `B0` and `B5_step` failed (`0/4`), while `O1` accidentally scored `4/4` ONLY because its broken regex deadlocked `cancel_reservation` 4–8 times in a row (freezing DB state). When `W*` properly unlocked confirmation, `cancel_reservation` executed WITHOUT prior `get_reservation_details` (`airline:0, 47`) and WITHOUT checking policy eligibility because `compile_policy_deterministic` produced `prereq=0, elig=[], forb=0` on `airline` (unlike `retail`, which got `prereq=1` on `get_order_details`).
  2. **Handoff confirmation false positive:** In `airline:1`, the LLM policy compiler set `requires_confirmation=True` on `transfer_to_human_agents` (whose deterministic rule had `conf=False`), causing 5 consecutive confirmation blocks demanding user confirmation of the internal free-text `summary` string!
  3. **Companion `H37` field alias defect (found independently by teammate on `VAL`):** In `retail`, the compiler emitted `unobserved_eligibility_fields = ["its_status"]` when tool results already returned `"status"` for the exact verified entity `order_id`.

## Proposed General Architectural Fixes (Wave 6 Candidate)
Inspect `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-wave3-20261228/async_authority_guard/{policy_compiler.py,commit_gate.py,guard.py}` (read-only) and evaluate:
1. **Domain-agnostic Read-Before-Mutate Prerequisite (`d-prereq`)**: For ANY mutating tool taking an entity ID parameter (`<entity>_id`) when the toolset contains a pure-read lookup tool for the same `<entity>` (`get_<entity>_*`, `lookup_<entity>*`, `fetch_<entity>*`, `read_<entity>*`) and the policy contains verification/eligibility language, require that read tool to have succeeded on that entity ID before allowing mutation (deterministic + cannot be stripped by LLM compiler).
2. **Handoff / Escalation Confirmation Guard**: Never allow LLM compiler override to set `requires_confirmation=True` on pure escalation/handoff tools (`transfer_to_human*`, `escalate_to_human*`, `handoff*`) unless the policy text explicitly names human transfer/escalation in a confirmation clause (and never demand literal confirmation of an internal `summary` prose argument).
3. **Entity-Scoped Field Alias Resolution (`H37` safe form)**: In `PolicyCondition._lookup` / `commit_gate`, resolve harmless possessive prefixes (`its_<k>`, `the_<k>`, `order_<k>`, `reservation_<k>`) ONLY against verified non-stale facts already bound to the SAME entity ID (never auto-authorizing missing/stale/other-entity facts!).
4. **Honest Evaluation Protocol After Test-Exposed Diagnosis**: Since these gaps were noticed on `tau2_test_locked (seed=101)`, what is the cleanest, scientifically honest protocol to validate Wave 6 without inflating claims (e.g., `VAL49` + `Hermes-3-Llama-3.1-8B` unseen backbone + unseen seeds `102` on `tau2`, explicitly disclosing `seed=101` as post-hoc diagnosis)?

Return a concise, hard-hitting Russian review with:
- Verdict: `APPROVE_BUILD` | `FIX_P0_BEFORE_BUILD` | `REJECT`
- Concrete P0/P1 flaws or security edge cases in fixes 1–3
- Exact anti-leakage evaluation rule for fix 4.
