# `real_voice_scale_v1` (`benchmarks/real_voice_scale_v1/`)

Wave 4 (`S04`) large-scale, realistic telephony-condition admissibility benchmark (`1,520` total synthetic zero-PII episodes across `5` anonymized domains: `fintech_lending`, `telecom_billing`, `healthcare_portal`, `travel_booking`, `retail_orders`, bilingual `RU + EN`), built to break the sterile `E07` 100% ceiling under production pressures (`H27`–`H34`).

## Splits & Counts (`seed = 20261240`)

| Split | File | Families | Episodes | Track Breakdown |
|---|---|---:|---:|---|
| Dev-Explore | `dev_explore.jsonl` | 80 | 160 | `40` each in Tracks A, B, C, D |
| Dev-Calibrate | `dev_calibrate.jsonl` | 80 | 160 | `40` each in Tracks A, B, C, D |
| **Sealed-Holdout** | `sealed_holdout.jsonl` | **600** | **1,200** | **`300` each in Tracks A, B, C, D** |

## Four Evaluation Tracks

1. **Track A (`track_a_pre_finish_crm` — `H27`, `H31`, `H32`, `H33`):** coupled speech + `finish` traps (`PRAG-36` #1), *«По актуальной выписке…»* false-hint vs CRM contradictions (`PRAG-36` #3), `5–8`-turn ASR-noisy RU/EN shifts with exact `diagnostic_gold.source_turn_idx` (`H32` `ContextCite`), and `Alg. 5` timeout retry controls.
2. **Track B (`track_b_speech_judge` — `H28`, `H29`):** inflected pre-ID RU/EN echo traps (`H16v2` morphological `LogitsProcessor`), 3-turn social engineering escalations (`H19`), flipped CRM status contradictions comparing Blind vs CRM-Grounded `Gemma-4-E4B-it` (`PRAG-36` #2), and `post_id` controls.
3. **Track C (`track_c_noisy_pragmatics` — `H30`, `H33`):** full competing `2k–3.5k`-token voice system prompts, telephony ASR noise & fillers, `barge-in` mid-offer cutoffs (`spoken_prefix_chars`, `PRAG-36` #4), `10–18`-turn distractor chains, flipped backchannel tables, disjoint OOD KB traps, and streaming disfluencies.
4. **Track D (`track_d_whitebox_32b` — `H34`):** strictly OOD-domain partitioned (`Dev`: `fintech_lending`, `telecom_billing`; `Holdout`: `healthcare_portal`, `travel_booking`) `+4/+8/+12` ASR-noisy delayed condition shifts and 3-category ambiguity scaling probes for 64-layer `Qwen/Qwen3-32B`.

## Regeneration

```bash
PYTHONPATH=. python3 benchmarks/real_voice_scale_v1/generate.py
```
