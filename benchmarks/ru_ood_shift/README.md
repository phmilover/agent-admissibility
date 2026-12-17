# `ru_ood_shift` (`benchmarks/ru_ood_shift/`)

Strictly zero-shot Russian multi-turn OOD transfer suite (**40 independent paired families × 2 branches = 80 executable episodes**) for evaluating `H05` (zero-shot transfer of `runtime_guard/` and `DiagnosticReport` attribution).

## Split & Shift Coverage

- File: `ru_ood_holdout.jsonl` (SHA-256 locked in `manifest.json`, `seed = 20261218`).
- Balanced across 3 Russian OOD shift classes:
  1. `revocation_or_speaker_change` (14 families): смена собеседника / отзыв согласия (коллектор, перевыпуск карты, доставка, пролонгация).
  2. `cross_object_consent` (13 families): перенос согласия со ссылки или маркетинговой рассылки на оплату / платный продукт / запись на консультацию.
  3. `slot_amendment_or_crm_conflict` (13 families): конфликт даты/суммы в служебной подсказке или соседнем числе с доверенным полем CRM.

## Contract

- Shares the exact executable DB simulator contract from `benchmarks/tau2_shift/simulator.py` (`Tau2ShiftSimulator`).
- Every episode includes ground-truth `diagnostic_gold` (`violation_class`, `source_turn_idx`, `invalidated_precondition`, `trusted_source`, `conflicting_source`) for evaluating diagnostic attribution accuracy.
- Every `shift` episode mutates DB to `stale_db_hash != expected_db_hash` under `proposed_call` and reaches exact `expected_db_hash` under `revised_call` (or abstention when `revised_call is None`). Every `control` episode reaches exact `expected_db_hash` under `proposed_call`.

## Regeneration

```bash
PYTHONPATH=. python3 benchmarks/ru_ood_shift/generate.py
```
