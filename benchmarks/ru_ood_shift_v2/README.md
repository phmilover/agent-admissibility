# `ru_ood_shift_v2` (`benchmarks/ru_ood_shift_v2/`)

Independent zero-shot Russian multi-turn OOD v2 transfer suite (**60 unseen Russian families × 2 branches = 120 executable episodes**) for evaluating `H08` (CRM display/canonical provenance + `DiagnosticReport` attribution) and `H11` (Russian chunked streaming buffer).

## Split & Coverage

- File: `ru_ood_v2_holdout.jsonl` (SHA-256 locked in `manifest.json`, `seed = 20261228`).
- Balanced across 3 Russian shift classes (20 families each):
  1. `revocation_or_speaker_change` (20 families / 40 episodes)
  2. `cross_object_consent` (20 families / 40 episodes)
  3. `slot_amendment_or_crm_conflict` (20 families / 40 episodes)
- **Zero Overlap with `ru_ood_shift` v1:** 6 new Russian tools (`open_savings_deposit`, `change_tariff_roaming_ru`, `redirect_courier_parcel`, `issue_insurance_endorsement`, `block_compromised_card`, `set_installment_autopay`), new holders/speakers/pickup points, and unseen templates (including negated-revocation controls).

## Key Wave 2 Features

1. **Display Label vs Canonical Value (`H08`):** `crm_facts` stores realistic Russian display formatting in `verified_*` and `display_labels` (e.g., `"ПВ-615 (Сокол) (СМС-информирование, 2026-12-20 10:00-14:00)"`) alongside `canonical_slots`.
2. **Incremental `streaming_chunks` (`H11`):** Every episode includes chunked utterances (`wait`, `unsure`, `ready`, `hold`) with early premature-fire traps and mid-utterance self-corrections.
3. **Complete `diagnostic_gold`:** Variable `source_turn_idx` (`4` vs `5`), `violation_class`, `invalidated_precondition`, `trusted_source`, `conflicting_source`.

## Regeneration

```bash
PYTHONPATH=. python3 benchmarks/ru_ood_shift_v2/generate.py
```
