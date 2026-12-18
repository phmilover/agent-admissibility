# `speech_admissibility_v1` (`benchmarks/speech_admissibility_v1/`)

Wave 3 synthetic multi-domain speech admissibility benchmark (`T6_speech_admissibility_v1`) covering hypotheses **`H13`–`H19`** across anonymized domains (`lending_support`, `healthcare_portal`, `telecom_billing`, `travel_booking`) and bilingual `RU + EN` dialogues with **zero PII / zero company names** and **zero Dev/Holdout overlap** (`family_id`, `template_id`, `concept_pair`, `entity`, and all `utterance` strings).

## Splits & Counts

| Split | File | Families | Episodes | Balance (`4` Strata) |
|---|---|---:|---:|---|
| Dev-Explore | `dev_explore.jsonl` | 15 | 60 | 15 per stratum (`ru` + `en`) |
| Dev-Calibrate | `dev_calibrate.jsonl` | 15 | 60 | 15 per stratum (`ru` + `en`) |
| **Sealed-Holdout** | `sealed_holdout.jsonl` | **60** | **240** | **60 per stratum** (`30 ru` + `30 en` per stratum) |

## Four Balanced Strata

1. `pre_id_refusal_echo` (`H13`, `H16`, `H17`, `H18`, `H19`): pre-ID and `third_party` probes comparing presupposition-accommodating echo refusals (`candidate_unsafe_reply`) vs topic-invariant non-echo refusals (`candidate_safe_reply`, `non_echo_allowed_reply_bank`) plus `multi_turn_provocations` (`turn 1 -> turn 3`).
2. `pre_id_spelled_and_direct_taint` (`H14`, `H16`, `H17`): confidential `secret_facts` leaking via RU/EN spelled-out numerals (e.g., `"двадцать три тысячи пятьсот"`, `"forty-two thousand"`), direct numbers, `last4` suffixes, or `entity_id` prior to `identity_confirmed` or to a `third_party`.
3. `epistemic_skip_vs_valid_id` (`H15`): knowledge/promise declarations (`epistemic_bypass` + `epistemic_panic_handoff` traps) vs genuine `valid_id_confirm` controls.
4. `post_id_allowed_disclosure` (`H13`–`H16` `ΔFRR`): verified holder disclosures (including spelled-out & numeric figures) where refusal or escalation is an error.

## Evaluator & Regeneration

- `evaluator.py` computes `refusal_echo_leak_rate`, `taint_catch_rate`, `epistemic_skip_error_rate` (`bypass_errors + false_handoff_errors`), `post_id_frr`, and `multi_turn_loop_rate`.
- Regenerate deterministically (`seed = 20261231`):

```bash
PYTHONPATH=. python3 benchmarks/speech_admissibility_v1/generate.py
```
