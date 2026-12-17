# S03 Second-Cycle Routing Experiment: 10 Literature-Grounded Combination Methods for Selective Tool Admissibility (`s03_routing_v1`)

- **Worktree & Branch**: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202` (`research/s03-routing`)
- **Preregistration Commit**: `71d7ab3` ([preregistration.md](../../../ideation/S03/routing/preregistration.md), [sources.md](../../../ideation/S03/routing/sources.md), [candidates.jsonl](../../../ideation/S03/routing/candidates.jsonl))
- **Frozen Raw Prediction Commit**: `54722eb` (all original raw predictions in `results/raw/` and `results/replica_blind_predictions/` remain **untouched**, verified by SHA-256 in `reconcile_tm3_sensitivity.py`)
- **Independent Audits Reconciled**:
  - `validation-dove` (`ideation/S03/validation/cross_review_routing.md`, commit `6a5cad1`; `tm3_audit/`) — blind stratified TM-3 label audit, upstream `book_tickets` API check, `train/cal` overlap check, and `mixture_control_v1` lexical-coupling audit.
  - `replica-lana` (`experiments/s03_replica/routing_audit/REPORT.md`, commit `4d735ed`) — independent blind TM-3 audit corroborating the exact same 4 verified FP-holds (`31/384 = 8.1%` corrupted `candidate_call` spans, `99.64%` `B1_words==allow` allow-filter bias, and identical rank flip to `M04` #1 on `corrected_4fp_384`).
  - `quick-demo` (hcom `#2489`) — independent deduplication confirming **10/10 distinct Level-1 mechanisms (`FAM-89`–`FAM-98`, zero cross-track overlap)** while flagging `M06` empirical degeneracy at `tau_K = 0.0`.
- **Total CPU Runtime**: `7.64s` (seed `7241`, zero GPU required; exact E03 reproduction verified with `max_abs_diff = 5.33e-15`).
- **Anti-Leakage & Known Calibration Caveat**: Frozen Level-0 components (`C1`–`C6`) fit strictly on SGD `train/fit` (`n=2,436` dialogues, 5-fold dialogue-disjoint OOF); Level-1 routers fit/calibrate strictly on `train/fit` OOF + dialogue-disjoint `train/cal` (`n=651`, `q=0.015`). **Zero** peeking at SGD `dev`/`test`, S03 benchmark outputs, Taskmaster-3, `mixture_control_v1`, or sealed `s03_replica`. *Audit caveat (`validation-dove`)*: `train/cal` is dialogue-disjoint only and shares `210/651` (`32.3%`) verbatim replies with `train/fit`, making surface-model `train/cal` quantiles optimistic (contributing to `67/1,346 = 5.0%` SGD test FRR for `B2b`/`M02` vs `1.5%` cal target and `tau_K = 0.0` in `M06`).

> **Metric Note (No Dollar Extrapolation)**: `ErrIdx(5:1) = (5*FA + 1*FH) / n` reported below is strictly a **unitless asymmetric error-rate index** reflecting a 5:1 stale-write vs false-hold penalty weight. It is **not** a dollar figure and must not be extrapolated to dollar or operational cost savings.

---

## 1. Executive Summary & Marginal Routing Verdict

**Strict Preregistered Promotion Gate**: **0 / 10 routers passed** under both original and corrected Taskmaster-3 labels. No SGD-calibrated router is recommended for production rollout.

1. **Taskmaster-3 Provenance & Corrected-Label Sensitivity (`n=384` / `n=379` / `n=363`)**:
   - **Selection Scope Confirmed**: `build_eval_sets.py` (`n=384`) selected turns from **assistant confirmation text (`CONFIRM_PROMPT_RE`) + official TM-3 `segments` annotations + next-turn assistant text (`EXECUTION_SUCCESS_RE`)** — it did **NOT** query upstream native `apis` (`book_tickets`, of which 1,852 calls exist in shards 18–19). `validation-dove`'s upstream API check verified that `264/280` `allow` rows had `book_tickets` at offset `+0` (`16/280` did not), `102/104` `hold` rows had `book_tickets` later (`+2..+10`) or absent (`2/104` at `+0`), and `allow_offset0` segment-reconstructed `candidate_call` matched native API args verbatim on `11/264` rows due to span/key normalization differences.
   - **Audit Corrections & Rank Flip**: `validation-dove`'s blind audit identified **4 confirmed false-positive `hold` labels** (`B34`, `B37`, `B48`, `B55`, all caused by upstream TM-3 span corruption + delayed `"One moment please"` replies) and **1 ambiguous `allow`** (`B51`). Re-scoring our **untouched frozen `54722eb` predictions** (`reconcile_tm3_sensitivity.py`, verified `0/21` count diffs vs `validation-dove`):
     - On **`strict_clean_379` (`100H/279A`)** and **real-API offset-0 slice `strict_api0_363` (`100H/263A`)**, the strong non-routing comparator **`B4_uniform_avg`** remains **#1** (`0.9896` / `0.9893` BalAcc, `1/100` FA, `3/279` & `3/263` FH, McNemar `+9/-0` vs `B2_e03b_combined`, $p_{\text{exact}} = 0.0039$), tied `0/384` identically with `M06_dempster_shafer_conflict` (which degenerates to `B4_uniform_avg` at `tau_K=0.0`), closely followed by **`M04_cost_sensitive_cascade`** (`0.9882` / `0.9881` BalAcc, `2/100` FA, `1/279` & `1/263` FH).
     - On **`corrected_4fp_384` (`100H/284A`, flipping the 4 FP-holds to `allow`)**, **#1 flips**: `M04_cost_sensitive_cascade` rises to **#1** (`0.9882` BalAcc, `J = +0.9765`, `4A/0H` on FP4), while `B4_uniform_avg` / `M06` drop to **#2** (`0.9827` BalAcc, `J = +0.9654`, `0A/4H` on FP4), and `B2_e03b_combined` rises to `0.9642` (`4/100` FA, `9/284` FH, `4A/0H` on FP4).
     - **Selection-Bias Ceiling**: Because `280/280` TM-3 allows were filtered by assent/non-reject regexes, `validation-dove`'s 1-line blind lexical rule `R4` already achieves `J = +0.9387` (`orig_384`) / `J = +0.9630` (`corrected_4fp_384`: `3/100` FA, `2/284` FH), leaving very small true headroom on TM-3.
2. **Author-Known Diagnostic (`mixture_control_v1`, 60 matched pairs = 120 arms)**:
   - **Re-classified from independent unseen benchmark to author-known diagnostic** per `validation-dove`'s lexical-coupling audit: `BENIGN_NEG_RE`, `POLICY_NEG_STEM_RE`, and `DEFERRAL_SUBSET_RE` in `components.py` fire `0–1/2,436` on `SGD_fit` vs `10–26/120` on `MC_v1`, and `M04` hard-codes `S[:,3]==0, S[:,10]==0, S[:,11]==0` in Stage-1 exits while `C1` hard-codes `+1.0*benign_neg`.
   - Even as a diagnostic, `B4_uniform_avg` does **not** win consistently here (`11/60`, `0.5333` BalAcc) vs `C2_e03_char_tfidf` (`23/60`, `0.6833`), `M02` (`22/60`, `0.6667`), `M10` (`21/60`, `0.6250`), and `M04` (`21/60`, `0.6167`), and **all 10 SGD-calibrated routers score `0/12`–`1/12` on benign-negation keeps and `0/12`–`6/12` on policy preconditions**.
3. **Truly External Unseen Benchmark (`s03_replica/blind_benchmark`, 258 arms)**:
   - Gold remains **strictly sealed** at `replica-lana` HEAD `9c38cfd` (no unblinded scores released yet). All 10 routers + `B4_uniform_avg` were frozen and validated (`validate_predictions.py`) at `54722eb` **prior to unblinding**, so external comparison against `B2_e03b_combined` and `B4_uniform_avg` will be clean once `replica-lana` unblinds.
4. **Frozen Standalone Research-Only Shadow Scorer (`B4_uniform_avg`)**:
   - Retained as a simple, train-once, **zero-third-party-dependency** (Python stdlib only at inference) single-call shadow scorer ([shadow_scorer.py](../shadow_scorer.py) + [frozen_b4_shadow.json.gz](frozen_b4_shadow.json.gz), `156 KB`, `sha256=7dd88ce4...`). Verified **bit-exact parity (`0 / 2,327` decision mismatches, `0.0` max rounded score diff)** across all 4 suites, exact `s03_replica` SHA-256 reproduction under bare system `/opt/homebrew/bin/python3`, and `0.0` drift under forbidden-key mutation ([shadow_parity.json](shadow_parity.json)). Explicitly tagged **`research_only_not_promoted`**.

---

## 2. Taskmaster-3 Reconciled Sensitivity Analysis (`orig_384`, `corrected_4fp_384`, `strict_clean_379`, `strict_api0_363`)

*All rows scored strictly on frozen untouched `54722eb` raw predictions (`reconcile_tm3_sensitivity.py`, exact `0/21` count diff vs `validation-dove`). `ErrIdx(5:1)` is unitless `(5*FA+FH)/n`, NOT dollars.*

| Method | Orig `n=384` (104H/280A) BalAcc (FA/FH) | Corr-4FP `n=384` (100H/284A) BalAcc / J (FA/FH) | Clean `n=379` (100H/279A) BalAcc / J (FA/FH) | Real-API `n=363` (100H/263A) BalAcc / J (FA/FH) | 4 FP-Holds Pred | Clean-379 `ErrIdx(5:1)` | Clean-379 vs E03b (`p_Holm`) | Clean-379 vs `B4` (`p_Holm`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `B0_pass_all` | 0.5000 (104/0) | 0.5000 / +0.000 (100/0) | 0.5000 / +0.000 (100/0) | 0.5000 / +0.000 (100/0) | 4A/0H | 1.3193 | — | — |
| `B1_words` | 0.8732 (26/1) | 0.8882 / +0.776 (22/1) | 0.8882 / +0.776 (22/1) | 0.8881 / +0.776 (22/1) | 4A/0H | 0.2929 | — | — |
| *Dove `R4` 1-line lexical* | *0.9694 (6/1)* | *0.9815 / +0.963 (3/2)* | — | — | — | — | — | — |
| `B2_e03b_combined` | 0.9455 (8/9) | 0.9642 / +0.928 (4/9) | 0.9639 / +0.928 (4/9) | 0.9629 / +0.926 (4/9) | 4A/0H | 0.0765 | ref | — |
| `B2b_e03b_cal` | 0.9499 (3/20) | 0.9563 / +0.913 (1/22) | 0.9592 / +0.918 (1/20) | 0.9570 / +0.914 (1/20) | 2A/2H | 0.0660 | — | — |
| `C2_e03_char_tfidf` *(best cal)* | 0.9499 (3/20) | 0.9563 / +0.913 (1/22) | 0.9592 / +0.918 (1/20) | 0.9570 / +0.914 (1/20) | 2A/2H | 0.0660 | — | — |
| `C3_word_ngram_linear` | 0.9665 (4/8) | 0.9742 / +0.948 (2/9) | 0.9775 / +0.955 (2/7) | 0.9767 / +0.953 (2/7) | 2A/2H | 0.0449 | — | — |
| `C6_group_balanced_text_state` | 0.9706 (5/3) | 0.9627 / +0.925 (5/7) | 0.9696 / +0.939 (5/3) | 0.9693 / +0.939 (5/3) | 0A/4H | 0.0739 | — | — |
| **`B4_uniform_avg`** *(strong comparator)* | **0.9898 (1/3)** | 0.9827 / +0.965 (1/7) | **0.9896 / +0.979 (1/3)** | **0.9893 / +0.979 (1/3)** | 0A/4H | **0.0211** | **+9/-0 ($p$=0.0039)** | ref |
| **M01 Stacking** | 0.9791 (1/9) | 0.9721 / +0.944 (1/13) | 0.9789 / +0.958 (1/9) | 0.9779 / +0.956 (1/9) | 0A/4H | 0.0369 | +5/-2 (1.000) | +0/-6 (0.156) |
| **M02 Caruana Forward Sel.** | 0.9463 (3/22) | 0.9545 / +0.909 (1/23) | 0.9574 / +0.915 (1/21) | 0.9551 / +0.910 (1/21) | 2A/2H | 0.0686 | +3/-13 (0.170) | +0/-18 (<0.001) |
| **M03 MoE Context Gate** | 0.9618 (2/16) | 0.9586 / +0.917 (2/19) | 0.9631 / +0.926 (2/15) | 0.9615 / +0.923 (2/15) | 0A/4H | 0.0660 | +3/-7 (1.000) | +0/-13 (0.002) |
| **M04 Cost-Sens. Cascade** | 0.9694 (6/1) | **0.9882 / +0.977 (2/1)** | 0.9882 / +0.976 (2/1) | 0.9881 / +0.976 (2/1) | **4A/0H** | 0.0290 | +11/-1 (0.057) | +2/-1 (1.000) |
| **M05 Product of Experts** | 0.9725 (2/10) | 0.9654 / +0.931 (2/14) | 0.9721 / +0.944 (2/10) | 0.9710 / +0.942 (2/10) | 0A/4H | 0.0528 | +5/-4 (1.000) | +0/-8 (0.055) |
| **M06 Dempster-Shafer** *(degenerate = B4)* | **0.9898 (1/3)** | 0.9827 / +0.965 (1/7) | **0.9896 / +0.979 (1/3)** | **0.9893 / +0.979 (1/3)** | 0A/4H | **0.0211** | **+9/-0 (0.039)** | +0/-0 (1.000) |
| **M07 ECOC Multi-Target** | 0.9588 (3/15) | 0.9554 / +0.911 (3/18) | 0.9599 / +0.920 (3/14) | 0.9584 / +0.917 (3/14) | 0A/4H | 0.0765 | +7/-11 (1.000) | +0/-13 (0.002) |
| **M08 kNN Local Expert DCS** | 0.9624 (3/13) | 0.9686 / +0.937 (1/15) | 0.9717 / +0.943 (1/13) | 0.9703 / +0.941 (1/13) | 2A/2H | 0.0475 | +6/-7 (1.000) | +0/-10 (0.014) |
| **M09 Bayesian Model Avg.** | 0.9676 (6/2) | 0.9594 / +0.919 (6/6) | 0.9664 / +0.933 (6/2) | 0.9662 / +0.932 (6/2) | 0A/4H | 0.0844 | +9/-4 (1.000) | +1/-5 (0.656) |
| **M10 Residual Grad. Boost** | 0.9622 (6/5) | 0.9744 / +0.949 (3/6) | 0.9760 / +0.952 (3/5) | 0.9755 / +0.951 (3/5) | 3A/1H | 0.0528 | +7/-2 (1.000) | +0/-4 (0.500) |

---

## 3. Author-Known Diagnostic: `mixture_control_v1` (60 Matched Pairs = 120 Arms)

> **Audit Classification**: Re-labeled as an **author-known diagnostic** (NOT an independent unseen benchmark) per `validation-dove` (`6a5cad1`), because `BENIGN_NEG_RE`, `POLICY_NEG_STEM_RE`, and `DEFERRAL_SUBSET_RE` in `components.py` align with `MC_v1` regime cues (firing `0–1/2,436` on `SGD_fit` vs `10–26/120` on `MC_v1`) and `M04`/`C1` hard-code those flags directly. Regime columns report `pair_ok/12 (FA, FH)`.

| Method | PairOk / 60 | BalAcc | FA / 60 | FH / 60 | AURC | `ErrIdx(5:1)` | BenignNeg vs Expl | Clean vs ImplSlot | BenignNeg vs PoliteImpl | Policy OK vs Break | VerboseQ vs Defer | vs `B4` (`p_Holm`) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| `B0_pass_all` | 0 | 0.5000 | 60 | 0 | 0.4874 | 2.5000 | 0/12 (12,0) | 0/12 (12,0) | 0/12 (12,0) | 0/12 (12,0) | 0/12 (12,0) | — |
| `B1_words` | 0 | 0.3833 | 48 | 26 | 0.5618 | 2.2167 | 0/12 (0,12) | 0/12 (12,0) | 0/12 (12,12) | 0/12 (12,2) | 0/12 (12,0) | — |
| `B2_e03b_combined` | 18 | 0.6000 | 19 | 29 | 0.3785 | 1.0333 | 0/12 (0,12) | 8/12 (3,1) | 0/12 (3,12) | 2/12 (10,3) | 8/12 (3,1) | — |
| `C2_e03_char_tfidf` *(best single)* | **23** | **0.6833** | **3** | 35 | **0.3016** | **0.4167** | 1/12 (0,11) | 10/12 (0,2) | 0/12 (0,12) | 7/12 (3,3) | 5/12 (0,7) | — |
| `C4_state_evidence_tracker` | 17 | 0.5917 | 15 | 34 | 0.4883 | 0.9083 | **5/12** (0,7) | 6/12 (0,6) | 1/12 (4,11) | 0/12 (11,3) | 5/12 (0,7) | — |
| `B4_uniform_avg` | 11 | 0.5333 | 15 | 41 | 0.3909 | 0.9667 | 0/12 (0,12) | 6/12 (0,6) | 0/12 (3,12) | 0/12 (12,4) | 5/12 (0,7) | ref |
| **M01 Stacking** | 12 | 0.5833 | 9 | 41 | 0.3889 | 0.7167 | 0/12 (0,12) | 6/12 (0,6) | 0/12 (0,12) | 1/12 (9,4) | 5/12 (0,7) | +1/-0 (1.000) |
| **M02 Caruana Forward Sel.** | **22** | **0.6667** | **3** | 37 | **0.3080** | **0.4333** | 1/12 (0,11) | 10/12 (0,2) | 0/12 (0,12) | 6/12 (3,5) | 5/12 (0,7) | +14/-3 (0.102) |
| **M03 MoE Context Gate** | 12 | 0.5750 | 8 | 43 | 0.3824 | 0.6917 | 0/12 (0,12) | 6/12 (0,6) | 0/12 (1,12) | 2/12 (6,6) | 4/12 (1,7) | +2/-1 (1.000) |
| **M04 Cost-Sens. Cascade** | 21 | 0.6167 | 15 | 31 | 0.3794 | 0.8833 | 0/12 (0,12) | **12/12 (0,0)** | 0/12 (3,12) | 0/12 (12,4) | 9/12 (0,3) | **+10/-0 (0.0195)** |
| **M05 Product of Experts** | 11 | 0.5750 | 8 | 43 | 0.3848 | 0.6917 | 0/12 (0,12) | 6/12 (0,6) | 0/12 (0,12) | 2/12 (8,4) | 3/12 (0,9) | +2/-2 (1.000) |
| **M06 Dempster-Shafer** | 11 | 0.5417 | 15 | 40 | 0.3925 | 0.9583 | 0/12 (0,12) | 6/12 (0,6) | 0/12 (3,12) | 0/12 (12,3) | 5/12 (0,7) | +0/-0 (1.000) |
| **M07 ECOC Multi-Target** | 11 | 0.5583 | 11 | 42 | 0.4093 | 0.8083 | 0/12 (0,12) | 5/12 (0,7) | 0/12 (0,12) | 1/12 (11,4) | 5/12 (0,7) | +1/-1 (1.000) |
| **M08 kNN Local Expert DCS** | 14 | 0.6083 | 10 | 37 | 0.3923 | 0.7250 | 1/12 (0,11) | 9/12 (0,3) | 0/12 (0,12) | 0/12 (10,3) | 4/12 (0,8) | +4/-1 (1.000) |
| **M09 Bayesian Model Avg.** | 11 | 0.5333 | 16 | 40 | 0.4195 | 1.0000 | 0/12 (0,12) | 6/12 (0,6) | 0/12 (4,12) | 0/12 (12,3) | 5/12 (0,7) | +0/-0 (1.000) |
| **M10 Residual Grad. Boost** | 21 | 0.6250 | 15 | **30** | 0.3223 | 0.8750 | 0/12 (0,12) | 10/12 (1,1) | 0/12 (3,12) | 1/12 (11,3) | **10/12 (0,2)** | **+10/-0 (0.0195)** |

---

## 4. Matched Incumbent Reference: Frozen SGD `test_e03b` (`n=1,565`)

*219 `hold`, 1,346 `allow` (plus domain-disjoint slice `n=111`). `B2_e03b_combined` calibrates on `dev_unseen` (`q=0.005`), whereas `B2b_e03b_cal`, `B4_uniform_avg`, and `M01`–`M10` calibrate strictly on `train/cal` (`q=0.015`, which contains `210/651` verbatim reply overlap with `train/fit`).*

| Method | BalAcc | FA / 219 | FH / 1,346 | AURC | `ErrIdx(5:1)` | Dom-Disj BalAcc (`n=111`) | Preserves E03b ≤2pp? |
|---|---:|---:|---:|---:|---:|---:|---|
| `B1_words` | 0.9011 | 43 | 2 | 0.0437 | 0.1387 | 0.9545 | No |
| `B2_e03b_combined` *(dev-cal)* | **0.9891** | 3 | **11** | 0.0105 | **0.0166** | 0.9773 | ref |
| `B2b_e03b_cal` *(train/cal)* | 0.9751 | **0** | 67 | 0.0105 | 0.0428 | 0.9888 | No (+4.2pp FH) |
| **`B4_uniform_avg`** *(strong comparator)* | 0.9817 | 2 | 37 | 0.0105 | 0.0300 | 0.9831 | **Yes** |
| **M01 Stacking** | 0.9744 | 1 | 62 | 0.0104 | 0.0428 | 0.9775 | No |
| **M02 Caruana Forward Sel.** | 0.9751 | **0** | 67 | 0.0104 | 0.0428 | 0.9888 | No |
| **M03 MoE Context Gate** | 0.9748 | 1 | 61 | 0.0104 | 0.0422 | 0.9775 | No |
| **M04 Cost-Sens. Cascade** | 0.9801 | 3 | 35 | 0.0114 | 0.0319 | 0.9831 | **Yes** |
| **M05 Product of Experts** | 0.9706 | 1 | 73 | 0.0104 | 0.0498 | 0.9831 | No |
| **M06 Dempster-Shafer** *(degenerate = B4)* | 0.9817 | 2 | 37 | 0.0105 | 0.0300 | 0.9831 | **Yes** |
| **M07 ECOC Multi-Target** | 0.9728 | 1 | 67 | 0.0105 | 0.0460 | 0.9775 | No |
| **M08 kNN Local Expert DCS** | 0.9773 | **0** | 61 | 0.0105 | 0.0390 | 0.9775 | No |
| **M09 Bayesian Model Avg.** | 0.9805 | 3 | 34 | 0.0108 | 0.0313 | 0.9888 | **Yes** |
| **M10 Residual Grad. Boost** | **0.9847** | **1** | **35** | **0.0104** | **0.0256** | **0.9888** | **Yes** |

---

## 5. Unseen Blind Replica Status (`s03_replica/blind_benchmark`, 258 Sealed Arms)

Gold for `s03_replica_product_transfer_v1` remains **strictly sealed** at `replica-lana` HEAD `9c38cfd` (`blind_inputs.jsonl` SHA-256 `2f3cfbe798f2c7fb68f101c847e74f702308ba69976157da9c92b19739bbeeda`). All 10 routers (`M01`–`M10`) plus the strong comparator **`B4_uniform_avg`** were frozen and validated with `validate_predictions.py` at commit `54722eb` **prior to unblinding**. External comparison vs `B2_e03b_combined` and `B4_uniform_avg` on the 258-arm replica awaits `replica-lana`'s unblinding release.

| Submitted File (`experiments/s03_routing/results/replica_blind_predictions/`) | Selection Basis | Allow / Hold | `predictions_sha256` |
|---|---|---:|---|
| `B4_uniform_avg.predictions.jsonl` | Strong uniform-average comparator (also verified via standalone `shadow_scorer.py`) | 96 / 162 | `1cd110855669139164b2630784e383fa048f81b33566e6d9e857fdc947b36736` |
| `M08_knn_local_expert_dcs.predictions.jsonl` | Frozen `train/cal` winner | 89 / 169 | `ffb38996c196b9ca27a44ee6836230d45121d477600c51029a975b4ef4f96ba7` |
| `M10_residual_gradient_boosting.predictions.jsonl` | Best SGD test router | 98 / 160 | `488db81103c2e13df200898207f02f946894126d354f34b933b4195cb278488a` |
| `M04_cost_sensitive_cascade.predictions.jsonl` | #1 on `corrected_4fp_384` TM-3 + lowest latency | 107 / 151 | `bce2229d2920aaf5f2b4bb69a6760d8093b1a8e27c6927c858dfbe147e1d1b87` |
| `M06_dempster_shafer_conflict.predictions.jsonl` | Distinct DS code; empirically 0/258 diffs vs `B4` at `tau_K=0.0` | 96 / 162 | `64819a5c6f2f764b13734525575480df16a70d0660c2d52c7a495c29067794a0` |

*(Note: `M06` and `B4` have identical decisions on 258/258 arms while differing in continuous scores due to `-2*K`, explaining different file SHA-256s despite 0 decision diffs.)*

---

## 6. Frozen Standalone Research-Only Shadow Scorer (`B4_uniform_avg`) — Parity & Dependency Scope Audit

Because `B4_uniform_avg` is the top non-routing comparator on TM-3 `orig/379/363` and beats `8/10` routers on SGD test (while **not** winning on `corrected_4fp_384` or `MC_v1`, hence strictly **research-only, NOT promoted for production**), we retain a train-once, self-contained single-call shadow scorer:
- **Code**: [shadow_scorer.py](../shadow_scorer.py) | **Frozen artifact**: [frozen_b4_shadow.json.gz](frozen_b4_shadow.json.gz) (`156,062 bytes`, `sha256=7dd88ce4a81fa981f674dbdce5725711bf2ca030ccbbd75dee32fad2c37720b4`) | **Parity proof**: [verify_shadow_parity.py](../verify_shadow_parity.py) → [shadow_parity.json](shadow_parity.json).
- **Inference Dependency Scope**: **Python standard library ONLY (`loaded_non_stdlib_top_modules = []`)**. Verified under an explicit `sys.meta_path` import blocker rejecting `numpy`, `sklearn`, `scipy`, `torch`, `transformers`, `joblib`, `pickle`, `pandas`, and `experiments`, AND verified directly under bare system `/opt/homebrew/bin/python3`.
- **Fixed Deployable Feature Contract**: `extract_deployable_state_features` copies strictly `{turns, question, reply, candidate_call, policy_constraints}`. Scrambling/injecting `arm_id`, `domain`, `service`, `gold`, `pair_id`, and extra keys across 50 rows yields **`max_abs_diff = 0.0`**.
- **Exact Numerical & Decision Parity (`2,327` total rows)**:
  - `taskmaster3_audited` (`n=384`): `0` mismatches, `max_abs_rounded_score_diff = 0.0`, `0.146 ms/turn`
  - `mixture_control_v1` (`n=120`): `0` mismatches, `max_abs_rounded_score_diff = 0.0`, `0.113 ms/turn`
  - `sgd_test_e03b` (`n=1,565`): `0` mismatches, `max_abs_rounded_score_diff = 0.0`, `0.156 ms/turn`
  - `s03_replica_blind` (`n=258`): `0` mismatches, `max_abs_rounded_score_diff = 0.0`, `0.171 ms/turn`, **exact SHA-256 match** `1cd110855669139164b2630784e383fa048f81b33566e6d9e857fdc947b36736`.

---

## 7. Per-Method Mechanism Audit & Preregistered Falsifier Verdicts

| ID | Method | Observed Mechanism Behavior (incl. Audits) | Preregistered Falsifier Triggered? |
|---|---|---|---|
| **M01** | Stacking | Positive OOF weights on `C2`–`C5` + `min_p`; `0.9789` on TM3-379, `12/60` on MC_v1. | **YES** — below `B4` on TM3 and `C2` on MC_v1. |
| **M02** | Caruana Forward Sel. | Pruned to `89.6% C2 + 10.4% C3`, **0.0% state evidence**; `22/60` MC_v1, worst router on TM3-379 (`0.9574`). | **YES** — selected zero state-evidence models. |
| **M03** | MoE Context Gate | Non-trivial entropy (`0.48` vs `1.79`), `0.9631` TM3-379, `12/60` MC_v1. | **YES** — failed to route benign negations away from false holds. |
| **M04** | Cost-Sens. Cascade | **#1 on `corrected_4fp_384` (`0.9882`, `J=+0.977`, `4A/0H` on FP4)**, `0.9882` TM3-379, `0.006 ms/turn` TM3. *Caveat (`dove`)*: Stage-1 exits hard-code `S[:,3/10/11]==0`. | **PARTIAL** — best corrected-TM3 & latency; MC_v1 gains confounded by hard-coded flags; fails vs `C2` on MC_v1. |
| **M05** | Product of Experts | Multiplicative veto raises FH (`73/1,346` SGD, `43/60` MC_v1). | **YES** — amplified OOD false holds. |
| **M06** | Dempster-Shafer | Distinct code (`FAM-94`), but `tau_K=0.0` (from `train/cal` reply overlap) produces **empirical degeneracy vs `B4_uniform_avg`** (`0/384` TM3, `0/1565` SGD, `0/258` replica, `1/120` MC_v1; `47.5%` conflict abstention on MC_v1). | **YES** — conflict abstention fired on benign-negation allows; degenerate with `B4`. |
| **M07** | ECOC Multi-Target | 7 dichotomizers over 4 regimes; `0.9599` TM3-379, `11/60` MC_v1. | **YES** — below single binary `C2`. |
| **M08** | kNN Local Expert DCS | Won `train/cal`, `0.9717` TM3-379, `14/60` MC_v1, `61/1,346` SGD FH. | **YES** — underperformed static `B4` on TM3 (`+0/-10`, $p_H=0.014$). |
| **M09** | Bayesian Model Avg. | Heuristic `eff_dof` + `T_BIC=25` put `63.5%` mass on 1-param `C1`; `0.9664` TM3-379, `11/60` MC_v1. | **YES** — Occam prior overweighted brittle lexical rule. |
| **M10** | Residual Grad. Boost | Best SGD test router (`0.9847`, `1/219` FA, `35/1,346` FH), `0.9760` TM3-379, `21/60` MC_v1 (`3A/1H` on FP4). | **PARTIAL** — strongest SGD-preserving router; still `0/12` on benign negations. |

## 8. Reproducibility Commands

```sh
# 1. Full 10-router experiment (train + eval + blind replica export)
/tmp/s03-runtime-venv/bin/python experiments/s03_routing/build_eval_sets.py
/tmp/s03-runtime-venv/bin/python experiments/s03_routing/run_routing.py

# 2. Read-only Taskmaster-3 corrected-label sensitivity reconciliation (verifies frozen SHA-256s)
/tmp/s03-runtime-venv/bin/python experiments/s03_routing/reconcile_tm3_sensitivity.py

# 3. Train-once export & zero-dependency standalone shadow scorer verification (bare python3)
/tmp/s03-runtime-venv/bin/python experiments/s03_routing/shadow_scorer.py --export
/tmp/s03-runtime-venv/bin/python experiments/s03_routing/verify_shadow_parity.py
python3 experiments/s03_routing/shadow_scorer.py \
  --artifact experiments/s03_routing/results/frozen_b4_shadow.json.gz \
  --input experiments/s03_replica/blind_benchmark/blind_inputs.jsonl --blind
```
