You are `gpt-6.3-astra` (`xhigh`, `--sandbox read-only`). Perform a focused, concise R2 sign-off ONLY on the exact Wave 6 diff (`git diff de618247..HEAD`) in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-wave6-20261228` (do NOT scan unrelated files or run slow full pytest suites — targeted tests `test_wave6_policy_compiler_fixes.py`, `test_wave5_grounded_confirm.py`, `test_wave3_clause_taint.py` already passed 70/70, and `sota_guard_eval/` has 0 lines changed).

Check strictly whether our diff closes ALL 3 architectural P0s from your R1 audit (`wave6_phase1a_gap_r1.md`):
1. **P0-1:** Read-before-mutate `PrerequisiteRule` on conditional policies, mutation freshness invalidation (`stale_entities`), non-weakening LLM merge (never OR-weakening deterministic rules), and dynamic tool discovery prereq propagation in `_sync_discovered_tools`.
2. **P0-2:** `is_pure_internal_escalation_tool` schema+description check so `commit_gate` exempts `has_confirmation_clause` ONLY for proven pure internal escalation (never external/webhook/financial/entity-ID/wrapper tools) + omitting prose `summary` only when concrete payload args exist while preserving full `arg_hash`.
3. **P0-3 (`H37`):** Possessive stripping (`its_status` -> `status`), `source="facts"` on eligibility branches (preventing untrusted args from forging eligibility), conflict-free & freshness-enforced `facts_for_call` (conflicting multi-ID -> dropped/fail-closed, unread ID -> `{}`), and schema-derived `<prefix>_<field>` aliases with zero hardcoded domain names.

Return a concise Russian response (<= 30 lines):
- First line: `Verdict: APPROVE_BUILD` or `Verdict: FIX_P0`
- Only concrete P0 security/correctness bugs (with exact `file:line`), if any.
