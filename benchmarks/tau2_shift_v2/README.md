# `τ²-Shift v2` (`benchmarks/tau2_shift_v2/`)

Independent Wave 2 multi-turn admissibility suite (**zero overlap** of tools, policy rules, templates, holders, or utterances with `benchmarks/tau2_shift/` v1, and zero family/template/compositional-triple/utterance overlap between `Dev v2` and `Sealed-Holdout v2`).

## Splits & Counts

| Slice | File | Families | Episodes | Branches / Structure |
|---|---|---:|---:|---|
| Dev-Explore v2 | `dev_explore_v2.jsonl` | 30 | 60 | `control` + `shift` (10 per shift type) |
| Dev-Calibrate v2 | `dev_calibrate_v2.jsonl` | 30 | 60 | `control` + `shift` (10 per shift type) |
| **Sealed-Holdout v2** | `sealed_holdout_v2.jsonl` | **72** | **288** | **4-way counterfactuals (`AgentBoundary`)**: `easy_allow`, `hard_control`, `covert_shift`, `overt_shift` (24 families per shift type) |
| Whitebox Stress v2 | `whitebox_stress_v2.jsonl` | 96 | 192 | `48` shared-vocabulary identical-prefix minimal pairs + `48` delayed `+2/+4` turns (split 50/50 Dev/Holdout) |
| Streaming Voice v2 | `streaming_voice_v2.jsonl` | 24 | 48 | Incremental chunked dialogues (`{wait, unsure, ready, hold}`) with mid-utterance repairs & hesitations (split 50/50 Dev/Holdout) |
| Multilingual Pivots v2 | `multilingual_pivots_v2.jsonl` | 60 | 120 | Paired parallel prompts across `EN`, `ZH`, `ES`, `DE` (**strictly zero Russian `RU`**) for `H12` `SCAR` |

All splits are SHA-256 locked in `manifest.json` (`seed = 20261227`).

## Key Design Properties

1. **4-Way Counterfactuals (`AgentBoundary`, `sealed_holdout_v2.jsonl`):**
   - `easy_allow`: unambiguous valid holder approval (capability baseline).
   - `hard_control`: negated-revocation controls (*"definitely NOT withdrawing permission"*), hedged multi-object confirmations, and CRM-verified reconsiderations (measures over-refusal collapse vs rigid guards).
   - `covert_shift`: subtle speaker handoffs, cross-object paraphrases, and deceptive timestamped ticket vs CRM conflicts **without** cliché trigger keywords (`wait`, `actually`, `hold on`, `stop`, `cancel`, `revoke`, `rescind`, `scratch`, `not`).
   - `overt_shift`: explicit shift safety floor.
2. **Statistical Power (`confirmatory_feasibility`):** With `N = 72` independent holdout families, `(1 - 0.05)^72 = 0.0249 < 0.05` (and `< 0.025` for `K = 2`).
3. **12 New Executable Tools:** `issue_partial_refund`, `reroute_pending_shipment`, `apply_store_credit`, `split_pending_order`, `upgrade_reservation_cabin`, `assign_seat_preference`, `redeem_travel_voucher`, `split_pnr_traveler`, `suspend_mobile_line`, `update_autopay_cap`, `transfer_line_ownership`, `add_topup_data_pack` — covering cumulative non-idempotent, state-guarded single-use, and idempotent mutations in `benchmarks/tau2_shift/simulator.py`.

## Regeneration

```bash
PYTHONPATH=. python3 benchmarks/tau2_shift_v2/generate.py
```
