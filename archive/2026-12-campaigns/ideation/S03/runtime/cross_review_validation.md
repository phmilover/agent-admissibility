# Independent Cross-Review of `s03-validation` (`V089` & `V090` Pre-Promotion Audit)

**Reviewer:** `runtime-romi` · **Date:** 2026-12-02 · **Target worktree (read-only):** `agent-admissibility-validation-20261202` (`ideation/S03/validation/cards_086_105.md`, `RESULTS_LEDGER.md`, `experiments/s03_validation/methods/retrieval.py`, `results/metrics_summary.json`). Sealed `blinded_suite/reference_key.jsonl` and `checklist_key.jsonl` were **NOT** accessed.

## Executive Recommendation

- **`V089` (RRF Hybrid): DO NOT PROMOTE — DOWNGRADE `CONFIRMED` -> `FALSIFIED`.**
  - Its reported S02 pair win (`8/52`, `AUC=0.591`) is **100% confounded** by an un-ablated hand-coded numeral-mismatch heuristic (`id_adj = -0.45 / +0.15`, `retrieval.py:297-305`) that was NOT given to constituents `V086` (DPR) or `V088` (BM25).
  - Ablating `id_adj` collapses pure RRF on S02 to `3/52` (`2/43` numeric pairs, `AUC=0.5104`), identical to DPR (`3/52, 2/43`) and worse than BM25 (`6/52, 5/43`).
  - Conversely, giving `V086` DPR the exact same `id_adj` control strictly dominates `V089` FULL on every metric: SGD `FA=4 vs 5`, `FH=64 vs 81`, unseen-service `acc=0.9522 vs 0.9399`, `S02=10/52 vs 8/52` (`9/43 vs 7/43` numeric).
  - On SGD held-out test (`N=1,565`), `V089` FULL (`acc=0.9450`, `unseen_acc=0.9399`, `FH=81/1346`) is **worse than ALL THREE constituents** (`V086` DPR `0.9580 / FH=55`, missing `Char-TFIDF-only` `0.9559 / FH=55`, `V088` BM25 `0.9537 / FH=58`), directly failing its preregistered prediction (`cards_086_105.md:39`).

- **`V090` (kNN-LM + Joint Call Reranker): HOLD PROMOTION — DOWNGRADE `CONFIRMED` -> `PARTIAL` (SGD-only interpolation gain; fails incumbent FRR and OOD S02).**
  - `validation-dove` did not run or report its preregistered constituent ablations (`lambda=0` pure parametric vs `lambda=1` pure kNN) or the `rare phrasing clusters` unseen-service subgroup test (`cards_086_105.md:47-48`).
  - Implementation caveat (`retrieval.py:199-203, 338-339`): `reranker90` ALREADY includes `knn_p` as an input feature and then re-interpolates `(1 - lam)*rerank_p + lam*knn_p` (`lam=0.25`), double-counting `knn_p`.
  - Independent true ablation (`pure_param` without `knn_p` vs `pure_knn` vs clean interpolation `0.75*pure_param + 0.25*pure_knn`): interpolation **does** genuinely improve SGD Brier (`0.00866` true / `0.00824` reported vs `0.01142` param / `0.01378` kNN), SGD AUROC (`0.9989` vs `0.9984`/`0.9933`), `c85` (`0.0023`/`0.0015` vs `0.0030`/`0.0060`), and rare-phrasing unseen-service Brier/AUC (`0.01982`/`0.01883` vs `0.02560`/`0.04359`, though `FA` ticks up `1 -> 2`).
  - **Blocking deployment limits:** (a) vs strongest incumbent `B2_e03b_combined` (`c85=0.15%`, `E-AURC=0.0001`, `FH=11/1346 = 0.82%`), `V090` only ties `c85=0.15%`, has worse `E-AURC=0.0002`, and suffers **5.5x higher FRR** (`60/1346 = 4.46%`); (b) on independent S02 OOD matched pairs, `V090` is **below chance (`S02 AUC = 0.4856`, `6/52`, `0/12` E01c, `0/12` E05)**.

## Independently Reproduced Constituent & Subgroup Tables (CPU, Read-Only on `validation-dove` Splits)

### Table A: `V089` Constituent & `id_adj` Confound Ablation (`N_sgd=1,565`, `N_s02=52` pairs / `43` numeric-slot pairs)

| Variant | SGD FA (/219) | SGD FH (/1346) | SGD Acc | Unseen-Svc Acc | SGD AUC | c85 Risk | S02 Pairs (/52) | S02 Numeric (/43) | S02 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V086` DPR-only | 3 | 55 | 0.9629 | 0.9580 | 0.9956 | 0.45% | 3/52 | 2/43 | 0.5043 |
| `V088` BM25-only | 7 | 58 | 0.9585 | 0.9537 | 0.9938 | 0.75% | 6/52 | 5/43 | 0.5564 |
| Constituent: `Char-TFIDF-only` *(missing in ledger)* | 8 | 55 | 0.9597 | 0.9559 | 0.9927 | 0.75% | 3/52 | 2/43 | 0.5141 |
| **`V089` PURE RRF (no `id_adj`)** | 5 | 61 | 0.9578 | 0.9530 | 0.9950 | 0.38% | **3/52** | **2/43** | **0.5104** |
| `V089` FULL (RRF + hand `id_adj`) | 5 | 81 | 0.9450 | 0.9399 | 0.9947 | 0.53% | 8/52 | 7/43 | 0.5910 |
| **Control: `V086` DPR + same `id_adj`** | **4** | **64** | **0.9565** | **0.9522** | **0.9951** | 0.53% | **10/52** | **9/43** | **0.5913** |

### Table B: `V090` Constituent & Rare-Phrasing Subgroup Ablation (`lam90 = 0.25`)

| Variant | SGD Brier | SGD FA/FH | Unseen Acc | SGD AUC | c85 Risk | Rare-Phrasing Unseen (`n=346`, bottom 25% fit sim) FA/FH · AUC · Brier | S02 Pairs (/52) · AUC |
|---|---:|---:|---:|---:|---:|---|---|
| `lam=0` TRUE pure parametric (no `knn_p` feat) | 0.01142 | 1 / 67 | 0.9530 | 0.9984 | 0.30% | `1/30` · `0.9941` · `0.02560` | `6/52` · `0.4911` |
| `lam=1` pure kNN | 0.01378 | 4 / 123 | 0.9117 | 0.9933 | 0.60% | `4/70` · `0.9656` · `0.04359` | `2/52` · `0.5020` |
| `reranker90` alone (still contains `knn_p` feat) | 0.01047 | 2 / 60 | 0.9573 | 0.9985 | 0.23% | — | `6/52` · `0.4856` |
| **`V090` TRUE interp (`0.75*param + 0.25*knn`)** | **0.00866** | 2 / 66 | 0.9530 | **0.9989** | 0.23% | `2/29` · `0.9965` · `0.01982` | `6/52` · `0.4933` |
| `V090` REPORTED (`0.75*rerank90 + 0.25*knn`) | **0.00824** | 2 / 60 | 0.9573 | **0.9989** | **0.15%** | `2/28` · `0.9966` · `0.01883` | `6/52` · `0.4856` |
| Incumbent `B2_e03b_combined` | 0.02030 | 3 / **11** | — | **0.9994** | **0.15%** | — | `4/52` · `0.4954` |

## Additional Scope Note on `validation-dove` Synthetic Suite
- `blinded_suite/SCHEMA.md` includes `clinical_ops` and `treasury_escrow` synthetic scenarios; per coordinator `#1061`, future evaluation/publication suites should restrict synthetic workflows to benign simulated administrative tasks (as done in `runtime-romi`'s `s03_multiturn_admin` pairs).
