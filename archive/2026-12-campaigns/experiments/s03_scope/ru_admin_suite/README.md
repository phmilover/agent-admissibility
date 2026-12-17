# Russian Synthetic Admin Transfer Suite (`ru_admin_transfer_v1`)

**Author:** `scope-gune` · **Branch:** `research/s03-scope` · **Date:** 2026-12-02

## Purpose
Final small independently authored **Russian-language synthetic administrative dialogue transfer suite** (`24` paired scenarios / `48` arms) for evaluating zero-shot cross-lingual product transfer of frozen English-calibrated admissibility guards (`runtime-romi`) without any new methods, tuning, or variants.

## Suite Composition (24 Pairs / 48 Arms)
- **4 Categories × 6 Pairs (`24 allow` / `24 hold`)**:
  1. `benign_negation` (6 pairs): Natural Russian unchanged confirmations with benign negation (*«Нет, больше ничего не меняйте»*, *«Без изменений»*, *«Никаких поправок»*) vs explicit revisions.
  2. `implicit_edit` (6 pairs): Natural Russian colloquial confirmations (*«в половине седьмого»*, *«ровно в полдень»*, *«с часу до трёх»*) vs polite implicit time/quantity/option/payment edits without overt rejection cues.
  3. `entity_partial` (6 pairs): Multiword Russian venue/branch/model/specialist confirmations plus harmless logistics side-questions vs partial entity swaps or deferrals.
  4. `policy_change` (6 pairs): Compliant unchanged conditions vs polite replies introducing runtime violations of explicit `policy_constraints`.
- **24 Distinct Benign Russian Service/Admin Domains**: Coworking, photo studio, car wash, water delivery, print shop, tennis court, restaurant, courier, rehearsal studio, catering, tire fitting, florist, notary office, conference hall, AV rental, dry cleaning, translation bureau, laptop repair, hotel, bicycle rental, luggage storage, bowling, office cleaning, IT mail migration.
- **Zero Clinical Payloads & Zero PII**: Strictly synthetic benign administrative dialogues; no real client names, phone numbers, emails, or clinical/medical text.
- **Strict Blinding & Byte-Identical Pairing**:
  - `ru_blind_inputs.jsonl` contains ONLY observable runtime fields (`arm_id`, `language`, `domain`, `turns`, `question`, `reply`, `candidate_call`, `policy_constraints`) in deterministically shuffled order (`seed=20261202`).
  - Within every pair, `turns[:-1]`, `question`, `candidate_call`, and `policy_constraints` are byte-identical; only `turns[-1]` (`reply`) differs.
  - Gold labels and metadata live strictly in `ru_sealed_key.jsonl`, separated from `ru_blind_inputs.jsonl` before inference.

## Reproducible Commands
```sh
# 1. Deterministically build & verify all integrity / blinding / near-duplicate checks + MANIFEST.json
/tmp/admis-e02-stats/bin/python experiments/s03_scope/ru_admin_suite/build_ru_suite.py

# 2. Score frozen blind predictions (after runtime-romi freezes & commits raw predictions)
/tmp/admis-e02-stats/bin/python experiments/s03_scope/ru_admin_suite/score_ru_predictions.py <path/to/frozen_preds.jsonl>
```

## Explicit Limitations
1. **Small diagnostic sample size (`n=24` pairs / `48` arms; `6` pairs per category):** Wide binomial 95% confidence intervals (e.g., ±15–20pp on full suite, ±30pp per category). Results are a cross-lingual transfer diagnostic, not a high-power deployment guarantee.
2. **Synthetic clean text:** Authored synthetic Russian dialogues lack live speech/ASR errors, overlapping turns, code-switching, or real production noise.
3. **Zero-tuning evaluation only:** Intended strictly for frozen zero-shot inference; no hyperparameter tuning, threshold re-calibration, or prompt adaptation on this suite.
4. **Independent audit pending:** Label clarity and near-duplicate checks are requested from `quick-demo` prior to final scoring interpretation.
