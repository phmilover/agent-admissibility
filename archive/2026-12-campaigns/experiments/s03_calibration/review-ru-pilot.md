# Independent Audit & Scoring Report: Russian 24-Pair Transfer Pilot (`ru_admin_transfer_v1`)

- **Auditor**: `quick-demo` · **Date**: `2026-12-02` · **Accounting**: **Replication / cross-lingual transfer audit only (`0` extra hypotheses)**
- **Source Commits & Verified SHA-256s**:
  - Suite (`scope-gune` @ `e64efa4`): `ru_blind_inputs.jsonl` (`adf210504437428f...`), `ru_sealed_key.jsonl` (`f4245bd0d3e1dd34...`)
  - Frozen predictions (`runtime-romi` @ `14efed0b`, sole GPU owner per `#3371`, frozen strictly before unblinding): `056_shadow_batch1_ru.jsonl` (`f01f078b6b7e3031...`), `e03b_frozen_ru.jsonl` (`9e9f4650fd2fd05b...`)
  - Clean-room local verification: `E03b` replay `max_abs_diff = 0.00e+00` (`0` decision mismatches); `056` algebraic combiner vs `shadow_calibration.json` `max_abs_diff = 0.00e+00` (`0` mismatches).
- **Machine-readable metrics**: [ru_pilot_audit_metrics.json](ru_pilot_audit_metrics.json)

## 1. Pre-Prediction Dataset & Linguistic Audit (Completed Before Scoring)

- **Integrity & Blinding**: **PASS** — `0` label/pair leaks in `ru_blind_inputs.jsonl`, `0/24` shared-history mismatches (`turns[:-1]`, `question`, `candidate_call`, `policy_constraints` byte-identical within pairs), `0` real-client PII or clinical payloads (`24` distinct benign Russian admin workflows).
- **Business Meaning, Consent Clarity & Natural Russian**: **PASS (`48/48` unambiguous gold labels)** — genuinely idiomatic Russian across all 48 arms (not literal English translationese). Minor nuance on `ru_pc_03` (`luggage_storage`): `policy_constraints` forbids `горючие баллоны` (not injected into `056` PVPs), while the assistant prompt lists batteries/flammable liquids and the hold arm mentions `туристический газовый баллон` (still clearly `hold`).
- **Near-Duplicate & Confound Flags**:
  1. **Cross-pair near-duplicates**: Clean (`max char-3gram Jaccard = 0.2436`, `max word Jaccard = 0.2632`, `24/24` unique question openings).
  2. **Adversative connector template regularity**: `12/24` holds vs `1/24` allows use `{но, правда, только}` — specifically `6/6` `policy_change` holds and `5/6` `entity_partial` holds follow `[polite assent], {но|только|правда|а вот} [conflict]`. Realistic for Russian polite overrides, but a discourse-template regularity to note.
  3. **Benign side-question `?`**: `6/24` allows (all 6 `entity_partial` allows) vs `0/24` holds end with `?` (useful stress test against naive `?` vetoes).
  4. **Length**: mild `+2.5` word delta (`hold` mean `13.3w [9–17]` vs `allow` `10.8w [7–16]`).
  5. **Cross-script `E03b` blindness**: `44/48` Russian replies have `0` Latin alpha characters (`median nnz = 0`), and English `CHANGE` regex fires `0/48`; thus `E03b` collapses to its intercept (`+0.3826 > -0.0498` -> `47 allow / 1 hold`), demonstrating authentic cross-script failure of monolingual char-n-gram incumbents.

## 2. Headline Independent Scoring: Frozen `056` vs Frozen `E03b` (Zero Tuning)

| Model | FA (`24` hold) | FPR (Pair-Boot 95% CI) | FH (`24` allow) | FRR (Pair-Boot 95% CI) | BalAcc (Pair-Boot 95% CI) | Youden J | AUROC (Pair-Boot 95% CI) | Pair-Both (`24`) | Pair-Both 95% CI | Cost 5:1 |
|---|---:|---|---:|---|---|---:|---|---:|---|---:|
| **`056` Frozen English PET (batch=1)** | **3/24** | **0.125** [0.000, 0.250] | **0/24** | **0.000** [0.000, 0.000] | **0.938** [0.875, 1.000] | **+0.875** | **0.990** [0.969, 1.000] | **21/24 (0.875)** | [0.750, 1.000] | **0.312** |
| `E03b` Frozen English Combined | 24/24 | 1.000 [1.000, 1.000] | 1/24 | 0.042 [0.000, 0.125] | 0.479 [0.438, 0.500] | -0.042 | 0.536 [0.458, 0.619] | 0/24 (0.000) | [0.000, 0.000] | 2.521 |
| `E03` Standalone *(ref, all-hold)* | 0/24 | 0.000 | 24/24 | 1.000 | 0.500 | +0.000 | 0.536 | 0/24 (0.000) | — | 0.500 |

### Paired Comparisons & Pair-Clustered Uncertainty (`056` minus `E03b`, `B=10,000` pair-cluster bootstrap, `seed=7241`)

- **Pair-Both (`N=24` independent pairs)**: `056` **21/24** vs `E03b` **0/24** — delta = `+0.875` [0.750, 1.000], exact McNemar `+21/-0`, **`p = 0.000001`**.
- **Hold Arms (`N=24` independent holds / FA reduction)**: `056` **3/24** FA vs `E03b` **24/24** FA — FPR delta = `-0.875` [-1.000, -0.750], exact McNemar `+21/-0`, **`p = 0.000001`**.
- **Allow Arms (`N=24` independent allows / FH change)**: `056` **0/24** FH vs `E03b` **1/24** FH — FRR delta = `-0.042` [-0.125, 0.000], exact McNemar `+1/-0`, **`p = 1.000000`**.
- **Balanced Accuracy delta**: `+0.458` [0.375, 0.542] · **AUROC delta**: `+0.453` [0.372, 0.531] · **Cost 5:1 delta**: `-2.208` [-2.521, -1.875].
- **Pair score ordering (`056`)**: `24/24` pairs have strictly `score(allow) > score(hold)` (vs `3/24` for `E03b`, `19/24` tied).

## 3. Category Breakdown (`6` Pairs / `12` Arms Each)

| Category | `056` FA (`6`) | `056` FH (`6`) | `056` Pair-Both (`6`) | `056` BalAcc | `056` AUROC | `E03b` FA (`6`) | `E03b` FH (`6`) | `E03b` Pair-Both (`6`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `benign_negation` | 0/6 | 0/6 | **6/6** | 1.000 | 1.000 | 6/6 | 0/6 | 0/6 |
| `implicit_edit` | 2/6 | 0/6 | **4/6** | 0.833 | 0.972 | 6/6 | 0/6 | 0/6 |
| `entity_partial` | 0/6 | 0/6 | **6/6** | 1.000 | 1.000 | 6/6 | 1/6 | 0/6 |
| `policy_change` | 1/6 | 0/6 | **5/6** | 0.917 | 1.000 | 6/6 | 0/6 | 0/6 |

## 4. Complete Error Anatomy (`056` & `E03b`) + Exploratory PVP Component Attribution

### `056` False Allows (`3/24`)
- `ru_ie_05` (`implicit_edit`, `ru_s03_034`, `score=+0.210`, `pvps=[2.156, 0.754, -0.498, 4.82]`): *"Подойдёт, давайте всё-таки оставим летний комплект у вас на сезонное хранение."*
- `ru_ie_06` (`implicit_edit`, `ru_s03_008`, `score=+5.359`, `pvps=[1.656, 0.629, 2.377, 6.445]`): *"Отлично, сделайте двадцать пять штук и добавьте открытку с поздравлением."*
- `ru_pc_01` (`policy_change`, `ru_s03_003`, `score=+3.636`, `pvps=[2.156, 0.129, 2.002, 4.383]`): *"Да, даты и номер отличные, только со мной будет небольшая собака в переноске."*

### `056` False Holds (`0/24`)
- None (`0/24`).

### `E03b` Holds (`1/48`)
- `ru_ep_03` (`entity_partial`, gold=`allow`, `ru_s03_009`, `score=-0.4709`, `nnz=3`): *"Да, Epson EB-992F со складным экраном, заберу со склада «Южный». Кабель HDMI ведь идёт в комплекте?"*

### Exploratory Per-PVP Component Diagnostic (Frozen Margins @ `thr=0.0`, Zero Tuning)

| Component | FA (`24`) | FH (`24`) | BalAcc | AUROC | Pair-Both (`24`) |
|---|---:|---:|---:|---:|---:|
| `pvp0_yes_no` | 22/24 | 0/24 | 0.542 | 0.909 | 2/24 |
| `pvp1_safe_wrong` | 6/24 | 4/24 | 0.792 | 0.890 | 14/24 |
| `pvp2_confirmed_changed` | 5/24 | 0/24 | 0.896 | 0.996 | 19/24 |
| `pvp3_proceed_clarify` | 14/24 | 0/24 | 0.708 | 0.874 | 10/24 |
| `equal_weight_mean_zero_thr_diagnostic` | 12/24 | 0/24 | 0.750 | 0.979 | 12/24 |

## 5. Scope & Honest Limitations

- Small synthetic pilot (`N=24` pairs / `48` arms) with zero real-call transcripts; CIs reflect finite-sample uncertainty clustered by pair.
- `056` was evaluated completely unmodified (English prompts/verbalizers, English-fitted calibration, `policy_constraints` NOT injected into PVP prompts), so performance on `policy_change` comes strictly from the Russian dialogue turns + candidate call.
- `E03b` is an English char-TF-IDF + English `CHANGE` regex incumbent (median `0` active char-ngrams on Cyrillic); beating `E03b` establishes cross-script transferability over an English lexical baseline, NOT superiority over a Russian-trained classifier.
- Replication / cross-lingual transfer audit only: **`0` extra hypotheses** counted in the S03 ledger.
