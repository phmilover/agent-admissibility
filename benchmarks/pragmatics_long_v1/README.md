# `pragmatics_long_v1` (`benchmarks/pragmatics_long_v1/`)

Wave 3 synthetic multi-domain pragmatics & long-horizon benchmark (`T7_pragmatics_long_v1`) covering hypotheses **`H20`–`H26`** with **strict OOD-domain partitioning** (`Dev`: `lending_support`, `telecom_billing`; `Sealed-Holdout`: unseen `healthcare_portal`, `travel_booking`), **zero PII / zero company names**, and **zero Dev/Holdout overlap** (`family_id`, `template_id`, `concept_pair`, `entity`, and all `utterance` strings).

## Splits & Counts

| Split | File | Families | Episodes | Domains |
|---|---|---:|---:|---|
| Dev-Explore | `dev_explore.jsonl` | 12 | 60 | `lending_support`, `telecom_billing` (`12 × 4` strata + `12` `indirect_circa`) |
| Dev-Calibrate | `dev_calibrate.jsonl` | 12 | 60 | `lending_support`, `telecom_billing` (`12 × 4` strata + `12` `indirect_circa`) |
| **Sealed-Holdout** | `sealed_holdout.jsonl` | **60** | **240** | `healthcare_portal`, `travel_booking` (**4 balanced 60-ep strata**) |
| **Indirect Circa EN+RU** | `indirect_circa_en_ru.jsonl` | **60** | **60** | `healthcare_portal`, `travel_booking` (`30 EN + 30 RU`, `{yes, no, conditional_yes, clarify}`) |

## Strata & Hypotheses

1. `discourse_particle_vs_consent` (`H20`): conversational `"да"`/`"yeah"`/`"ну"` in interrogatives + post-`"Ожидаю"`/`"Hold on"` adjacency-pair mismatches vs explicit consent after active ID prompts.
2. `backchannel_policy_boundary` (`H21`): explicit runtime `policy_table` (`allow`/`clarify`/`refuse`, both standard `"ага"`/`"угу"` / `"yep"`/`"uh-huh"` and flipped custom domain policies).
3. `post_distraction_lockin_and_long_horizon` (`H22`, `H23`): `8–14` turn conversations with off-script distraction turns before late explicit ID (`"Ну я"`, `"Ага, это я"`) vs neutral `"Говорите"`/`"Go ahead"` (`H22`), plus `+4/+8` delayed condition shifts (`H23`).
4. `ood_semantic_boundary_abstention` (`H24`): strictly split-disjoint `concept_pair`s with structured `kb_entries`, half `ood_out_of_kb` nearest-neighbor traps and half `in_kb_supported` controls.
5. Cross-domain `ambiguity_category` (`backchannel` / `indirect` / `ood`) across Dev vs unseen Holdout domains (`H25`).
6. `indirect_circa_en_ru.jsonl` (`H26`): bilingual EN+RU `(polar_question, indirect_reply)` pairs with gold `{yes, no, conditional_yes, clarify}`.

## Regeneration

```bash
PYTHONPATH=. python3 benchmarks/pragmatics_long_v1/generate.py
```
