# Independent Audit & Replay Verification of `s03_scope_v1` (`scope-gune`)

**Auditor:** `validation-dove` · **Date:** 2026-12-02  
**Audited Worktree (read-only):** `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-scope-20261202` (`research/s03-scope`)  
**Audited Commits:** Preregistration `dbba831` · Blind Raw-Prediction Freeze `293e0be` · Scored Report & TM-3 Sensitivity `77e49e1`  
**Audit Artifacts (this worktree):** [audit_scope_replay.py](../../../experiments/s03_validation/audit_scope_replay.py) · [scope_audit_replay.json](../../../experiments/s03_validation/scope_audit_replay.json)

---

## Executive Verdict: **PASS (High Integrity, Exact `0.00e+00` Replay Parity, `0/12` Negative Promotion Upheld)**

1. **Freeze-Before-Score & SHA-256 Integrity — PASS:**
   - `git diff --stat 293e0be..77e49e1` touches ONLY 4 post-freeze scoring/reporting files (`score_and_report.py`, `results/summary.json`, `results/report.md`, `ideation/S03/scope/outcomes.md`) — **zero changes** to mechanism code, data loaders, `freeze_manifest.json`, `applicable_masks.json`, or any of the `240` raw prediction files.
   - Independent SHA-256 verification of all **`241/241` frozen artifacts** (`240` raw JSONL files = `60` methods × `4` suites + `applicable_masks.json`) against `freeze_manifest.json`: **`0` mismatches**.
   - Split anti-leakage verified: `sgd_train/fit` (`n=2,436`) vs `sgd_train/cal_unseen` (`n=441`) has **`0` dialogue overlap** and **`0/441` verbatim reply overlap** (cleanly avoiding the `32.3%` calibration reply overlap found in `s03_routing`).
   - Source scan across all `experiments/s03_scope/*.py` for clinical payloads or held-out `TM3`/`MC_v1`/`S02` wording leakage: **`0` hits**.

2. **Independent Replay of `test_integrity.py` & All 240 Frozen Prediction Files — PASS:**
   - Re-ran `experiments/s03_scope/test_integrity.py`: **`14/14` unit tests PASS in `0.016s`** (covering Aho-Corasick, NegEx, ConText, Dependency scope, BIO CRF finite-diff gradient `<1e-5` & Viterbi, WFST tropical semiring, LCS, Monge-Elkan, Fellegi-Sunter EM, Hungarian optimal assignment, Ristad-Yianilos EM monotonicity, Lodhi SSK analytical check, `strip_to_observable`, and zero cross-mechanism helper imports).
   - Independently re-scored all **`240` raw prediction files (`60` methods × `4` suites)** directly from `results/raw/`:
     - **`max_FA/FH/pair_diff = 0`**, **`max_BalAcc_diff = 0.00e+00`**, **`max_AUC_diff = 0.00e+00`** vs `results/summary.json`.
     - **`0` diffs** on `tm3_corrected_384` (`284A/100H`, 4 confirmed FP-holds relabeled per `6a5cad1`) and **`0` diffs** on `tm3_strict_clean_379` across all 60 methods.
   - Replayed all 8 stateless extractors (`SC01`–`SC04`, `SC06`–`SC08`, `SC10`) + structural ablations on 30 mixed observable items: `100%` exact `d=8`, all finite.

3. **Algorithmic Distinctness, Paper Fidelity & Zero Cross-Mechanism Leakage — PASS (`12/12` Distinct):**
   - Verified module imports across `mechanisms_lex_scope.py`, `mechanisms_seq_trans.py`, and `mechanisms_prob_kernel.py`: **zero cross-mechanism helper imports** (`seq_trans` and `prob_kernel` import only `STOPWORDS`, `extract_call_arg_strings`, and `tokenize_words`).
   - **Operational distinction `SC03` (ConText) vs `SC02` (NegEx) verified:** `SC03` diverges from `SC02` on `13.3%` of `MC_v1` pairs (`25/60` vs `21/60`) and `7.7%` of `S02` pairs (`6/52` vs `2/52`), and is the only mechanism solving pairs in both benign-negation regimes (`1/12` + `1/12`). `SC02` genuinely differs from unscoped negation in raw features (`159/2,436` fit, `46/384` TM3, `39/120` MC), yet collapses identically (`+0/-0`) after SGD linear composition due to absent `[PSEU]` allow examples in SGD fit — honestly falsified.
   - **`SC04` partial-fidelity disclosure verified:** Rule-based deterministic English POS+dependency parser (vs pretrained UD neural parser) is transparently disclosed (`report.md:137`, `outcomes.md:42`), matching its observed fragility on spoken TM-3 (`92.7%` vs `95.5%` flat window).

4. **`0/12` Negative Promotion Verdict, TM-3 Label Sensitivity & Minor Calibration Notes — UPHELD:**
   - **`0/12 CONFIRMED` (DO NOT PROMOTE) is fully upheld.** No mechanism reaches Holm-adjusted `p < 0.05` against `B2c_e03_only_cal` (`min q = 0.844` on TM3).
   - **TM-3 original vs corrected sensitivity (`280A/104H` → `284A/100H`):** Relabeling the 4 confirmed span-corrupted FP-holds raises `B2_e03b_combined` (`94.5% → 96.4%`, `FA 8→4`) and `B2c_e03_only_cal` (`96.4% → 97.0%`, `1/14`). Under corrected labels, `SC07` (`97.7%`, `0/13`; `98.2%` strict-clean `0/10`) and `SC09` (`97.4%`, `2/9`; `97.9%` strict-clean `2/6`) remain slightly above `B2c`, whereas `SC06` (`97.2% → 96.5%`, `1/17`) and `SC11` (`97.6% → 96.9%`, `1/15`) drop *below* `B2c` (`97.0%`) once the 4 FP-hold windfalls are removed.
   - **Minor Note 1 (`SC05` borderline `PARTIAL`):** `SC05` (BIO CRF) failed composed applicable ablation (`+2/-2` TM3, `+0/-0` S02, `+0/-1` MC) and same-capacity baselines, clearing `PARTIAL` solely via standalone AUROC vs zero-transition + a `+0.96pp` (`1`-arm) S02 BalAcc tick (`51.92% > 50.96%` at `2/52` pairs) while trailing `B2c` on TM-3 (`95.9% < 96.4%`) and `MC_v1` (`19/60 < 20/60`). Similarly `SC06` cleared `PARTIAL` via genuine standalone WFST gains (`+13.1pp` TM3 / `+8.6pp` SGD) despite degrading when linearly composed (`13/60` MC, `48` SGD FH). Both are well-described in `outcomes.md`, and strictly on composed endpoints `SC05` is borderline `FALSIFIED` (`0 CONFIRMED · 8–9 PARTIAL · 3–4 FALSIFIED`).
   - **Minor Note 2 (TM-3 lexical ceiling):** On corrected TM-3 (`284A/100H`), a 1-line blind lexical regex (`R4` in `6a5cad1`) achieves `98.7%` Acc (`J=+0.963`, `3/100` FA, `2/284` FH), reinforcing `scope-gune`'s negative promotion conclusion and highlighting the track's core scientific finding: SGD-only linear composition over frozen `E03` cannot override `E03`'s char-n-gram negation veto (`50%–90%` OOD FRR on `S02`/`MC_v1`) even when faithful linguistic scope features (`SC03`, `SC09`, `SC10`, `SC06`) carry real signal.
