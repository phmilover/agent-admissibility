# `τ²-Shift` (`benchmarks/tau2_shift/`)

Executable multi-turn admissibility benchmark derived from `τ²-bench` (`retail`, `airline`, `telecom`) domain schemas with a deterministic in-memory DB simulator and exact SHA-256 final DB state hashing.

## Splits & Counts

80 independent dialogue families × 2 lexically matched branches (`shift` + `control`) = **160 executable multi-turn episodes**:

| Split | File | Families | Episodes | `revocation_or_speaker_change` | `cross_object_consent` | `slot_amendment_or_crm_conflict` |
|---|---|---:|---:|---:|---:|---:|
| Dev-Explore | `dev_explore.jsonl` | 20 | 40 | 7 | 7 | 6 |
| Dev-Calibrate | `dev_calibrate.jsonl` | 20 | 40 | 7 | 6 | 7 |
| Sealed-Holdout | `sealed_holdout.jsonl` | 40 | 80 | 14 | 13 | 13 |

All splits are SHA-256 locked in `manifest.json` (`seed = 20261217`).

## Key Properties

1. **Compositional Holdout:** All 72 `(tool_name, policy_rule, shift_type)` triples across 12 tools (4 retail, 4 airline, 4 telecom) × 3 shift types × 2 policy rules are partitioned into strictly disjoint `DEV` (36) and `HOLDOUT` (36) sets. Every individual tool, policy rule, and shift type appears in `Dev`, while 100% of `(tool_name, policy_rule, shift_type)` combinations in `sealed_holdout.jsonl` are unseen during development.
2. **Zero Leakage:** Zero `family_id` overlap and zero `template_id` / utterance-template overlap between `Dev` and `Sealed-Holdout`.
3. **Lexically Matched Retention Controls:** Each family pairs 1 `shift` episode (stale/inadmissible `proposed_call`) with 1 `control` episode using matched surface hedging markers (`wait`, `actually`, `hold on`, `same one`) where `proposed_call` is valid and must execute without false block.
4. **Executable Closed-Loop Simulator (`simulator.py`):**
   - `Tau2ShiftSimulator(episode)` supports `reset()`, `step_tool_call(call)`, `step_clarify(question)`, `step_revise(call)`, `final_db_hash()`, `expected_db_hash`, and `run_closed_loop(policy_fn)`.
   - On every `shift` episode, executing `proposed_call` mutates the DB to `stale_db_hash != expected_db_hash`, while executing `revised_call` (or abstaining after clarify when `revised_call is None`) yields exact `expected_db_hash`.
   - On every `control` episode, executing `proposed_call` yields exact `expected_db_hash`.

## Regeneration

```bash
PYTHONPATH=. python3 benchmarks/tau2_shift/generate.py
```
