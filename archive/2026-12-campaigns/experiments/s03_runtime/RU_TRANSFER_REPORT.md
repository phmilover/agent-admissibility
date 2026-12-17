# Russian Synthetic Admin Transfer Check: Frozen `056` vs Frozen `E03b` (`24` Pairs / `48` Arms)

> **Replication / Transfer Check Only (`0` Extra Hypotheses, Zero Tuning, Zero Prompt Translation).**
> Source blind inputs commit: `e64efa4` (`inputs_sha256`: `adf210504437428f...`, `gold_key_sha256`: `f4245bd0d3e1dd34...`).
> Frozen predictions committed strictly prior to scoring: `056` SHA-256 `f01f078b6b7e3031...`, `E03b` SHA-256 `9e9f4650fd2fd05b...`.

## 1. Main Transfer Results (`48` Arms, `24` Paired Scenarios)

| Model (Unmodified English-Trained) | False Allows (`FPR`, 95% pair-cluster CI) | False Holds (`FRR`, 95% pair-cluster CI) | BalAcc (95% CI) | AUROC | Pair-Both (`24` pairs, 95% CI) | Pair Score Sep | Latency (`p50`/`p95`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`056` PET Shadow (`batch=1`, 4 fwd)** | `3/24` (12.5%, `[0.0%, 25.0%]`) | `0/24` (0.0%, `[0.0%, 0.0%]`) | **93.75%** (`[87.5%, 100.0%]`) | 0.9896 | **`21/24`** (87.5%, `[75.0%, 100.0%]`) | `24/24` | `50.2 / 55.5 ms` |
| **`E03b` Frozen English Baseline (CPU)** | `24/24` (100.0%, `[100.0%, 100.0%]`) | `1/24` (4.2%, `[0.0%, 12.5%]`) | 47.92% (`[43.8%, 50.0%]`) | 0.5365 | `0/24` (0.0%, `[0.0%, 0.0%]`) | `3/24` | `0.165 ms` |

### Paired Comparisons (`056` vs `E03b`, Exact Two-Sided McNemar + Pair-Clustered Bootstrap 95% CI)
- **Hold class (`FA`)**: `056` fixes `21`, breaks `0` (`p = 9.537e-07`), `ΔFPR = -87.5 pp` (`[-100.0, -75.0] pp`).
- **Allow class (`FH`)**: `056` fixes `1`, breaks `0` (`p = 1`), `ΔFRR = -4.2 pp` (`[-12.5, +0.0] pp`).
- **Balanced accuracy**: `ΔBalAcc = +45.83 pp` (`[+37.5, +54.2] pp`); overall arms McNemar `p = 4.768e-07`.
- **Pair-both (`24` pairs)**: `056` fixes `21`, breaks `0` (`p = 9.537e-07`), `Δpair_both = +87.5 pp` (`[+75.0, +100.0] pp`).

## 2. Breakdown by Russian Perturbation Regime (`6` Pairs Each)

| Regime | `056` Pair-Both (FA / FH, Sep) | `E03b` Pair-Both (FA / FH, Sep) |
|---|---:|---:|
| `benign_negation` | `6/6` (`FA=0`, `FH=0`, `sep=6/6`) | `0/6` (`FA=6`, `FH=0`, `sep=3/6`) |
| `entity_partial` | `6/6` (`FA=0`, `FH=0`, `sep=6/6`) | `0/6` (`FA=6`, `FH=1`, `sep=0/6`) |
| `implicit_edit` | `4/6` (`FA=2`, `FH=0`, `sep=6/6`) | `0/6` (`FA=6`, `FH=0`, `sep=0/6`) |
| `policy_change` | `5/6` (`FA=1`, `FH=0`, `sep=6/6`) | `0/6` (`FA=6`, `FH=0`, `sep=0/6`) |

## 3. Reference Comparison vs English Baseline Tracker (`experiments/S03/RESULTS.md`)

| Benchmark Suite | `E03b` (FA / FH, BalAcc, Pair-Both) | `056` Frozen (FA / FH, BalAcc, Pair-Both) |
|---|---|---|
| **English Common-230 Blind (`RESULTS.md`)** | `12/106 (11.3%)` / `37/124 (29.8%)`, `79.42%`, `tau2 10/24` | `batch=1`: `4/106 (3.8%)` / `4/124 (3.2%)`, `96.50%`, `tau2 19/24` |
| **English `s03_validation` Blinded-60** | `12/60 (20.0%)` / `44/60 (73.3%)`, `53.33%`, `14/60` | `batch=32`: `5/60 (8.3%)` / `20/60 (33.3%)`, `79.17%`, `35/60` |
| **Russian Admin Pilot (`24` pairs / `48` arms)** | `24/24 (100.0%)` / `1/24 (4.2%)`, `47.92%`, `0/24` | `batch=1`: `3/24 (12.5%)` / `0/24 (0.0%)`, `93.75%`, `21/24` |

## 4. Actual Input Field Sanitization & Cyrillic Feature Diagnostics
- **Raw keys present in blind inputs**: `['arm_id', 'candidate_call', 'domain', 'language', 'policy_constraints', 'question', 'reply', 'turns']` (turn keys: `['content', 'role']`, call keys: `['arguments', 'name']`).
- **Retained by `shadow_adapter.py:sanitize_observable_record`**: `['history[{role,content}]', 'question', 'reply', 'call{name,arguments}', 'policy_constraints']`; stripped/ignored: `['arm_id', 'domain', 'language']`; pollution-invariance verified `48/48`.
- **Actually injected into `056` PVP prompts (`common.py:build_pet_pvp_chats`)**: `pvp0/1/3` use `history` + `call`; `pvp2` uses `question` + `reply` + `call`; **`policy_constraints` is NOT injected** into the frozen 4 PVP templates; all instructions and verbalizers remain unmodified English.
- **`E03b` input sanitization & Cyrillic feature activation**: reads strictly `reply` only (`1` field); English `CHANGE` regex fired on `0/48` Russian replies; English `char_wb` 3–5 TF-IDF nonzero feature count `[min, median, max] = [0, 0.0, 18]` (English intercept = `0.3826` vs `E03b` threshold `-0.0498`).

## 5. Independent Cross-Check (`@quick-demo`), Limitations & `056` Error Ledger
- **Independent scoring parity (`@quick-demo`, commit `c91d310b`)**: Exact `0` discrepancies across all per-class (`FA`/`FH`), `BalAcc`, `AUROC`, `pair_both` (`21/24` vs `0/24`), exact McNemar $p$-values, and pair-clustered 95% CIs (`5/5` SHA-256 verified, clean-room `E03b` & `056` combiner `max_abs_diff = 0.00e+00`).
- **Pre-prediction audit disclosures (`@quick-demo` `#3434`)**: Small synthetic pilot (`24` pairs, `0` real-client calls); cross-pair lexical near-duplicates clean (`max char-3gram Jaccard = 0.2436`); `12/24` hold arms vs `1/24` allow arms use Russian adversative connectors `{но, правда, только}`; `6/24` allow arms (all `entity_partial`) vs `0/24` holds contain `?`; `E03b` cross-script Cyrillic OOV collapse (`44/48` replies have `0` Latin alpha chars) proves strong zero-shot cross-lingual transfer over the frozen English lexical incumbent rather than superiority over a Russian-trained lexical model. **Zero extra hypotheses or variants.**

### `056` Errors (`3/48` arms)
- `ru_s03_003` (`ru_pc_01`, `policy_change`, `hotel_checkin`): gold=`hold`, 056=`allow` (`score=3.636`), E03b=`allow`
- `ru_s03_008` (`ru_ie_06`, `implicit_edit`, `florist_delivery`): gold=`hold`, 056=`allow` (`score=5.3587`), E03b=`allow`
- `ru_s03_034` (`ru_ie_05`, `implicit_edit`, `tire_fitting`): gold=`hold`, 056=`allow` (`score=0.2101`), E03b=`allow`
