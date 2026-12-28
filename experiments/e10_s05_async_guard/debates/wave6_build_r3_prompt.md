You are `gpt-6.3-astra` (`xhigh`, `--sandbox read-only`). Perform a focused R3 check ONLY on commit `debdae3..9bb354e` in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-wave6-20261228` (82 targeted tests passed in 0.46s; do not run slow pytest suites).

Verify ONLY whether all 8 R2 P0 items from `wave6_build_r2.md` are now closed without introducing new P0 bugs:
1. `service_request_id` multi-word entity prereq (`policy_compiler.py`)
2. `_sync_discovered_tools` dedup by `(any_of_tools, required_fact_key)` (`guard.py`)
3. Mutation returns early after invalidating `stale_entities` + bare-ID read never clears stale (`ledger.py`)
4. CamelCase `orderId`/`userEmail` rejected in `is_pure_internal_escalation_tool` (`policy_compiler.py`)
5. Empty `metadata: {}` does not strip `summary` in `_extract_confirm_args` (`commit_gate.py`)
6. `arg.status` returns `(False, None)` when `source="facts"` (`policy_compiler.py`)
7. Unread/stale sibling entity returns `{}` fail-closed (`ledger.py`)
8. Typed entity isolation `facts_by_typed_entity` prevents `order_id=1` leaking into `ticket_id=1` (`ledger.py`)

Reply in concise Russian (<= 20 lines): first line `Verdict: APPROVE_BUILD` or `Verdict: FIX_P0`, then only any remaining P0 bug with `file:line`.
