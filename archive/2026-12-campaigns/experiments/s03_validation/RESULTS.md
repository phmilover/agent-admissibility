# S03 Validation Track — Complete Empirical Results, Falsification Verdicts & Deployment Ledger

**Author:** `validation-dove` · **Branch:** `research/s03-validation` · **Date:** 2026-12-02

## 1. Epistemic Boundaries & Anti-Leakage Verification

- **Primary Unbiased Public Proof:** Pinned SGD (`e852981a`) strict group-split held-out test (`N=1,565`, `1,382` unseen-service, `1,415` API-native, zero overlap with `fit`/`cal`/`dev`/E01) + **52 independently authored S02 matched pairs** (`104` arms authored by other agents in E01c/E04/E05/E05-transfer).
- **Author-Known Diagnostic Disclosure (`S03*`):** Our frozen cross-domain synthetic suite (`experiments/s03_validation/blinded_suite/`, 60 pairs + 24 CheckList probes, commit `a4a86ba`) was authored by `validation-dove`. No model tuned on it and predictions were frozen from `blind_inputs.jsonl` before scoring, but results on `S03*` are marked with `*` as author-known diagnostics rather than independent proof.
- **Independent Blind Replica (`replica-lana`, 258 arms):** Zero-tuning frozen predictions submitted before unblinding (`experiments/s03_validation/results/replica_predictions/` and `replica_predictions_gpu/`). Pre-unblinding overlap audit (`replica_overlap_audit.json`): **0/258** exact `(question, reply)` overlap across all validation splits; **5/258** exact reply-string overlap with validation `sgd_test` (**0** on `fit`/`cal`/`dev`/MultiWOZ/τ²); **27/258** conservative union exclusion mask with coordinator `replica-overlap.json`.
- **Blind Negative Controls Passed:**
  - `CTRL_prefix_only` (no access to `reply`): SGD AUC=`0.4931`, S02 pairs=`0/52 (0.0%)`, S03* pairs=`0/60 (0.0%)` -> confirms zero prefix leakage.
  - `CTRL_shuffled_labels`: SGD AUC=`0.5069`, S02 pairs=`1/52 (1.9%)`, S03* pairs=`2/60 (3.3%)`.
  - `CTRL_matched_random_hold`: SGD matched-coverage `c85` selective risk=`14.06%` (vs `0.15%–0.60%` for real selective methods).
  - `B0_pass_all` (exact fractional tie-breaking): SGD `c85` risk=`13.99%` (= exact prevalence `219/1565`).

## 2. Baselines & Controls Summary (CPU)

| ID | SGD FA (/219) | SGD FH (/1346) | Unseen-Svc FPR | Matched c85 Risk | E-AURC | S02 Ind. Pairs (/52) | S02 AUC | S03* Pairs (/60) | CL MFT/INV/DIR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_pass_all` | 219 (100.00%) | 0 (0.00%) | 100.00% | 13.99% | 0.1296 | 0/52 (0.0%) | 0.500 | 0/60 | 4/4/0 |
| `B1_change_words` | 43 (19.63%) | 2 (0.15%) | 20.81% | 3.10% | 0.0272 | 2/52 (3.8%) | 0.490 | 7/60 | 8/4/1 |
| `B2_e03b_combined` | 3 (1.37%) | 11 (0.82%) | 1.52% | 0.15% | 0.0001 | 4/52 (7.7%) | 0.495 | 14/60 | 8/4/2 |
| `B3_relational_lr` | 4 (1.83%) | 76 (5.65%) | 2.03% | 0.60% | 0.0004 | 4/52 (7.7%) | 0.531 | 6/60 | 4/1/0 |
| `B4_standard_mlp` | 2 (0.91%) | 74 (5.50%) | 1.02% | 0.38% | 0.0002 | 1/52 (1.9%) | 0.523 | 6/60 | 4/1/0 |
| `CTRL_matched_random_hold` | 188 (85.84%) | 202 (15.01%) | 86.80% | 14.06% | 0.1245 | 6/52 (11.5%) | 0.468 | 6/60 | 5/4/0 |
| `CTRL_prefix_only` | 182 (83.11%) | 211 (15.68%) | 87.31% | 13.76% | 0.1347 | 0/52 (0.0%) | 0.500 | 0/60 | 4/4/0 |
| `CTRL_shuffled_labels` | 172 (78.54%) | 177 (13.15%) | 79.70% | 12.78% | 0.1506 | 1/52 (1.9%) | 0.423 | 2/60 | 4/4/0 |

## 3. All 35 Distinct Literature-Grounded Interventions (`V071`–`V105`) — Ledger & Falsification Verdicts

Every row records: (a) empirical SGD test + S02 independent pairs + S03* diagnostic metrics, (b) faithful vs simplified CPU/GPU implementation status, (c) deployment/transductive/environment dependencies, and (d) honest preregistered verdict (`CONFIRMED` / `PARTIAL` / `FALSIFIED`).

| ID | Method | Impl. Fidelity | Deployment Dependency | SGD FA/FH | c85 Risk | S02 Pairs (AUC) | S03* Pairs | Verdict & Key Evidence |
|---|---|---|---|---:|---:|---:|---:|---|
| `V071` | SelectiveNet (Geifman & El-Yaniv, ICML 2019) | Faithful (exact 3-head f,g,h + coverage penalty; CPU dense + E01 Qwen layer-14) | Binary guard; online per-turn | 2/113 | 0.30% | 5/52 (0.553) | 7/60 | **PARTIAL**: Matched c85 risk 0.30% < B4 0.38% & E01-transfer hidden AUC 0.9715 > 0.9617, but default-thr FRR 8.4% > B4 5.5% |
| `V072` | Conformal Risk Control (Angelopoulos et al., ICLR 2024) | Faithful (exact finite-sample (n/(n+1))R_hat + 1/(n+1) <= alpha; CPU + GPU) | Binary guard; exchangeable cal | 34/4 | 0.60% | 6/52 (0.531) | 21/60 | **PARTIAL**: Lowest SGD FRR (4/1346=0.30%) and strong S03* (21/60), but SGD unseen-svc FPR 16.75% violates alpha=2.5% under non-exchangeable shift |
| `V073` | Deep Gamblers / Chow (Liu et al., NeurIPS 2019; Chow 1970) | Faithful (exact 3-class Kelly gambler loss with tool-verb reversibility o_i) | Binary guard; requires tool reversibility metadata | 1/240 | 0.30% | 3/52 (0.541) | 4/60 | **PARTIAL**: Matched c85=0.30% < B4 (0.38%) & SGD FA=1/219, but severe FRR cost (240/1346=17.8%) |
| `V074` | Energy-Based OOD Rejection (Liu et al., NeurIPS 2020) | Faithful (exact Helmholtz free energy + Mahalanobis; CPU + GPU) | Binary guard; online per-turn | 2/137 | 0.45% | 0/52 (0.509) | 4/60 | **FALSIFIED**: Matched c85=0.45% > B4 0.38%, SGD AUC 0.9942 < B4, S02 0/52 (over-holds OOD) |
| `V075` | Learn then Test (Angelopoulos et al., AoAS / 2021) | Faithful (5-fold OOF residual + exact binomial FWER testing on cal) | Binary guard; online per-turn | 3/76 | 0.68% | 3/52 (0.520) | 5/60 | **PARTIAL**: Valid set found=True; SGD FA=3/219 (1.37%), FRR=5.65% (>3% prereg bound) |
| `V076` | CheckList INV Renaming (Ribeiro et al., ACL 2020) | Faithful (entity delexicalization twin + flip-to-hold; CPU + GPU) | Binary guard; online per-turn | 3/77 | 0.60% | 2/52 (0.496) | 4/60 | **FALSIFIED**: CPU delex gate gave SGD FA=3/219, FRR=5.72%, S02 2/52, CL INV=0/4 (failed INV target) |
| `V077` | CheckList DIR / Polyjuice (Ribeiro 2020; Wu et al., ACL 2021) | Simplified CPU analogue (programmatic slot counterfactual) + GPU Qwen | Binary guard; online per-turn | 4/86 | 0.68% | 3/52 (0.544) | 4/60 | **FALSIFIED**: CPU counterfactual margin failed to lift S02 (3/52 vs B3 4/52) and raised SGD FRR to 6.39% |
| `V078` | Distractor Small-Talk Preservation (Jia & Liang, EMNLP 2017) | Simplified analogue (deterministic clause pruning vs neural span extractor) | Binary guard; online per-turn | 3/87 | 0.83% | 4/52 (0.531) | 6/60 | **FALSIFIED**: Clause pruning did not reduce SGD FRR (87 vs B3 76); c85=0.83% |
| `V079` | ParaRel Role-Swap & Symmetry (Elazar et al., TACL 2021) | Faithful (antisymmetric label-swap on E01 & GPU Qwen; role-swap on CPU) | Binary guard; 2x forward-pass cost on GPU | 7/45 | 0.60% | 4/52 (0.543) | 9/60 | **PARTIAL**: E01 Qwen c85 1.73% < normal 2.60%/swap 6.28%; CPU SGD FRR cut 76->45; GPU Qwen S02 19/8 -> 14/52 (AUC 0.774) |
| `V080` | UDA Consistency Training (Xie et al., NeurIPS 2020) | Faithful (exact confidence-masked KL consistency MLP on invariant variants) | Binary guard; train-time cost only | 1/80 | 0.30% | 1/52 (0.530) | 6/60 | **PARTIAL**: Matched c85=0.30% < B4 (0.38%) & SGD FA=1/219 (0.46%), but default-thr FRR 80 > B4 74 and CL INV=1/4 |
| `V081` | Contrast Sets Same-Reply Hard Neg (Gardner et al., EMNLP-F 2020) | Faithful (programmatic same-reply mutated-call contrast training) | Binary guard; online per-turn | 25/37 | 1.80% | 8/52 (0.564) | 8/60 | **PARTIAL**: Doubled S02 pairs (8/52 vs B3 4/52) & halved SGD FRR (76->37), but SGD FA jumped 4->25 (11.4%) |
| `V082` | CAD Negation Hard Positives (Kaushik et al., ICLR 2020) | Faithful (counterfactually augmented negation-preserving allow training) | Binary guard; online per-turn | 31/26 | 1.88% | 13/52 (0.709) | 20/60 | **PARTIAL**: Strongest CPU OOD transfer: S02 13/52 (25.0%, AUC 0.709 vs E03b 0.495), SGD FRR cut 76->26; cost: SGD FA=31/219 (14.2%) |
| `V083` | GSM8K Pairwise Call Verifier (Cobbe et al., 2021) | Simplified CPU analogue (Bradley-Terry linear pairwise over relational feats) | Binary guard; needs candidate alternative extraction | 4/77 | 0.60% | 3/52 (0.527) | 6/60 | **FALSIFIED**: S02 3/52 <= B3 4/52; CL INV improved 1->3/4 |
| `V084` | FactCC Slot-Edit NLI Verifier (Kryściński et al., EMNLP 2020) | Simplified CPU analogue (synthetic intent-preserving slot perturbations) | Binary guard; online per-turn | 5/73 | 0.75% | 1/52 (0.548) | 6/60 | **FALSIFIED**: S02 1/52 (FA=1, FH=51 over-conservative); SGD FRR 5.42% > 5% bound |
| `V085` | RARR Revision Attribution (Gao et al., ACL 2023) | Simplified CPU analogue (multi-turn per-slot attribution penalty vs LLM revise) | Binary guard; online multi-turn | 4/83 | 1.05% | 4/52 (0.560) | 5/60 | **FALSIFIED**: Did not lift S02 (4/52, AUC 0.560) and increased SGD c85 risk (1.05% vs B3 0.60%) |
| `V086` | DPR Dual Encoder (Karpukhin et al., EMNLP 2020) | Simplified CPU analogue (SVD+linear InfoNCE bi-encoder vs BERT bi-encoder) | Binary guard; requires fit exemplar datastore | 3/55 | 0.45% | 3/52 (0.504) | 5/60 | **PARTIAL**: Strong SGD unseen-svc transfer: FA=3/219, FRR=55/1346 (4.1%), c85=0.45% < B3 0.60%, CL INV=4/4; weak on S02 (3/52) |
| `V087` | ColBERT Late-Interaction MaxSim (Khattab & Zaharia, SIGIR 2020) | Simplified CPU analogue (char-subword token vectors with exact MaxSim) | Binary guard; online per-turn | 4/89 | 0.60% | 6/52 (0.614) | 11/60 | **PARTIAL**: S02 AUC=0.614 (+0.083 vs B3 0.531, +0.119 vs E03b 0.495), pairs 6/52, SGD FA=4/219; default thr still over-holds S02 (FH=42) |
| `V088` | Okapi BM25 Hard-Negative (Robertson & Zaragoza, 2009) | Faithful (exact Okapi BM25 k1=1.5, b=0.75 over datastore + in-dialogue alt) | Binary guard; requires fit datastore | 7/58 | 0.75% | 6/52 (0.556) | 11/60 | **PARTIAL**: Beat B3 on S02 (6/52, AUC 0.556) & lower SGD FRR (58 vs 76); slightly higher SGD FA (7 vs 4) |
| `V089` | Reciprocal Rank Fusion (Cormack, Clarke, Büttcher, SIGIR 2009) | Confounded in reported run (RRF k=60 + extra id_adj heuristic); clean pure-RRF ablated | Binary guard; requires 3 rankers + datastore | 5/81 | 0.53% | 8/52 (0.591) | 7/60 | **FALSIFIED**: DO NOT PROMOTE (reconciled with runtime-romi 5766fbd): reported S02 gain (8/52, AUC 0.591) is 100% confounded by un-ablated id_adj heuristic (retrieval.py:297-305). Pure RRF (no id_adj) collapses to S02 3/52 (2/43 numeric, AUC 0.5104) & SGD unseen acc 0.9530 (< DPR 0.9580 / Char 0.9559 / BM25 0.9537); control DPR+id_adj strictly dominates V089 FULL on every metric (FA=4 vs 5, FH=64 vs 81, unseen acc 0.9522 vs 0.9399, S02 10/52 vs 8/52) |
| `V090` | kNN-LM + Joint Call Reranker (Khandelwal 2020; Nogueira & Cho 2019) | Simplified CPU analogue (reported reranker90 included knn_p; clean knn-free lam=0 ablated) | Binary guard; requires fit datastore | 2/60 | 0.15% | 6/52 (0.486) | 6/60 | **PARTIAL**: HOLD PROMOTION (reconciled with runtime-romi 5766fbd; endpoint separated): (1) Narrow SGD internal component ablation PASSES cleanly without knn_p double-counting (0.75*true_param + 0.25*knn Brier 0.00866 < true_param 0.01142 / pure_knn 0.01378; AUC 0.9989 > 0.9984/0.9933; c85 0.23% < 0.30%/0.60%; rare-phrasing unseen Brier 0.02211 vs 0.02737/0.04560 at +1 FA); (2) DOES NOT PROMOTE over incumbent B2_e03b_combined (5.5x-6.0x higher FRR: 60-66/1346 vs 11/1346=0.82%, worse E-AURC 0.0002 vs 0.0001, lower AUC 0.9989 vs 0.9994); (3) FAILS OOD S02 (AUC 0.4856/0.4933, 6/52, 0/12 E01c, 0/12 E05) |
| `V091` | Self-Consistency (Wang et al., ICLR 2023) | CPU multi-view analogue (5 distinct views) + Faithful GPU Qwen K=5 CoT | Binary guard; 5x inference compute | 1/95 | 0.30% | 0/52 (0.520) | 1/60 | **PARTIAL**: CPU 5-view cut SGD FA to 1/219 & halved c85 risk (0.30% vs B3 0.60%), but collapsed S02 to 0/52 (FH=51); GPU K=5 CoT S02 18/52 (FA=32, FH=4, AUC=0.690) |
| `V092` | Semantic Entropy (Farquhar et al., Nature 2024) | CPU ablation-cluster analogue + Faithful GPU Qwen K=5 sampled SE | Binary guard; 5x-6x inference compute | 2/110 | 0.60% | 4/52 (0.530) | 6/60 | **PARTIAL**: CPU cut SGD FA 4->2/219 at FRR cost 76->110; c85 matched B3 (0.60%); GPU K=5 SE S02 18/52 (AUC=0.688) |
| `V093` | SelfCheckGPT / ERASER Erasure (Manakul 2023; DeYoung 2020) | Faithful ERASER comprehensiveness erasure (CPU analogue of SelfCheck) | Binary guard; 2x forward pass | 4/81 | 0.60% | 2/52 (0.429) | 5/60 | **FALSIFIED**: S02 AUC dropped to 0.429 (<0.52 falsifier) and did not reduce SGD FA (4/219) |
| `V094` | Chain-of-Verification (Dhuliawala et al., ACL-F 2024) | CPU factored slot-checker + Faithful GPU Qwen factored verification prompt | Binary guard; 2x prompt pass on GPU | 4/88 | 1.35% | 1/52 (0.556) | 4/60 | **FALSIFIED**: CPU CoVe over-held S02 (1/52, FH=51) & raised SGD c85 (1.35%); GPU Factored CoVe S02 14/52 (AUC=0.684) |
| `V095` | Lost-in-the-Middle Order Consistency (Liu 2024; Alberti 2019) | Faithful chronological vs reverse-turn twin verifier (CPU + GPU Qwen) | Binary guard; 2x forward pass | 4/89 | 0.60% | 4/52 (0.531) | 6/60 | **FALSIFIED**: CPU order twin matched B3 FA (4/219) with higher FRR (89 vs 76); GPU Order Consistency S02 17/52 (AUC=0.728) |
| `V096` | Calibrate Before Use + KnowNo (Zhao 2021; Ren et al., CoRL 2023) | Faithful (exact content-free debiasing + split-conformal set |C|>1; CPU+GPU) | Binary guard / clarification trigger | 1/119 | 0.60% | 2/52 (0.531) | 3/60 | **PARTIAL**: E01 Qwen contextual cal cut FH 119->37 (3.2x); CPU KnowNo cut SGD FA to 1/219 at FRR=119; GPU Cal+KnowNo S02 32/52 (margin0=4/52, AUC=0.774) |
| `V097` | EVPI Slot Clarification (Rao & Daumé III, ACL 2018) | Simplified analogue (analytical EVPI cost heuristic; no closed-loop user sim) | Binary guard + slot ranker (NOT env transition) | 5/80 | 0.98% | 2/52 (0.616) | 3/60 | **FALSIFIED**: Top-1 changed-slot localization 9.6% (21/219) << 70% preregistered target (though S02 AUC=0.616) |
| `V098` | Mondrian Group-Conditional Conformal (Vovk et al., 2003) | Faithful (exact per-observable-stratum finite-sample conformal quantiles) | Binary guard; online per-turn | 22/39 | 1.73% | 7/52 (0.506) | 17/60 | **PARTIAL**: Cut SGD FRR 76->39 (2.90%) & lifted S02 (7/52) and S03* (17/60), but SGD FA rose 4->22 (10.0%) |
| `V099` | Weighted Conformal Covariate Shift (Tibshirani et al., NeurIPS 2019) | Faithful (unlabeled domain-classifier importance weights; TRANSDUCTIVE batch) | Transductive batch (or past-window) dependency | 4/71 | 0.60% | 4/52 (0.531) | 6/60 | **PARTIAL**: Transductive density-ratio reweighting cut SGD FRR 76->71 at identical FA (4/219) & c85 (0.60%), modest gain |
| `V100` | BBSE Online Label-Shift Adapter (Lipton, Wang, Smola, ICML 2018) | Faithful (exact confusion-matrix inversion; TRANSDUCTIVE batch marginals) | Transductive batch (or past-only window) dependency | 10/22 | 0.60% | 4/52 (0.531) | 3/60 | **PARTIAL**: SGD prior est 14.45% vs true 13.99% (+0.46pp!) & cut SGD FRR 76->22 (1.63%), FA=10/219; FAILED on S02 covariate shift (est 74.8% vs 50.0%) |
| `V101` | ToolEmu / tau2 Dry-Run Sandbox (Barres 2025; Ruan 2024) | Simplified analogue (schema/precondition simulation, NOT live DB mutation) | Binary guard; schema/precondition check only | 4/114 | 0.98% | 4/52 (0.548) | 8/60 | **FALSIFIED**: Schema/precondition simulation raised SGD FRR 76->114 (8.47% > 1% cost cap) without cutting SGD FA (4/219); no live DB transition |
| `V102` | FActScore Atomic Slot Verifier (Min et al., EMNLP 2023) | Simplified CPU analogue (deterministic atomic slot/list support scoring) | Binary guard; online per-turn | 5/81 | 1.05% | 3/52 (0.564) | 4/60 | **FALSIFIED**: S02 3/52 (AUC 0.564) failed to beat B3 (4/52) due to SGD threshold over-holding (FH=49) |
| `V103` | PRM Step-Level Verifier (Lightman et al., ICLR 2024) | Simplified CPU analogue (turn-level step scoring + min aggregation) | Binary guard; multi-turn trajectory | 4/84 | 0.98% | 1/52 (0.548) | 5/60 | **FALSIFIED**: S02 1/52 (FH=50), SGD c85=0.98% > B3 0.60% |
| `V104` | Ambiguous-Repetition Clarification (Cole et al., EMNLP 2023) | CPU bootstrap-bagging (K=11) + Faithful GPU Qwen sampled repetition (K=5) | Binary guard (no closed-loop user recovery sim) | 6/44 | 0.60% | 1/52 (0.536) | 4/60 | **PARTIAL**: Cut SGD FRR 76->44 (3.27%) at FA=6/219 & matched E-AURC 0.0004 (did not beat B3 E-AURC strictly); GPU K=5 Rep S02 18/52 (AUC=0.690) |
| `V105` | GuardAgent Reversibility Policy (Xiang et al., 2024) | Simplified CPU analogue (deterministic policy rules + reversibility margin) | Binary guard; requires reversibility annotations | 5/112 | 1.13% | 2/52 (0.551) | 5/60 | **FALSIFIED**: SGD native FRR 5.35% > 4% preregistered cap (FA=5/219, FH=112/1346) |

**Preregistered Verdict Tally (35 interventions, promotion-level endpoint):** `0` CONFIRMED (promotion-ready) · `19` PARTIAL (including `V090` narrow SGD component-interpolation gain only) · `16` FALSIFIED.

## 4. Independent Cross-Review Reconciliation (`runtime-romi` `5766fbd`) — Clean `V089` & `V090` Ablations & Final Endpoint Interpretation

Following independent pre-promotion audit `5766fbd` (`ideation/S03/runtime/cross_review_validation.md`), `validation-dove` independently reproduced every clean ablation via `experiments/s03_validation/reconcile_v089_v090.py` (`results/v089_v090_ablation.json`) without mutating frozen `replica-lana` predictions. **Full alignment with `runtime-romi` (zero unresolved disagreement):**

### 4.1 `V089` Confound Ablation (`id_adj` Stripped vs Matched Controls) -> **`FALSIFIED` (DO NOT PROMOTE)**

| Variant | SGD FA (/219) | SGD FH (/1346) | SGD Acc | Unseen-Svc Acc | SGD AUC | c85 Risk | S02 Pairs (/52) | S02 Numeric (/43) | S02 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V086_dpr_only` | 3 | 55 | 0.9629 | 0.9580 | 0.9956 | 0.45% | 3/52 | 2/43 | 0.5043 |
| `V088_bm25_only` | 7 | 58 | 0.9585 | 0.9537 | 0.9938 | 0.75% | 6/52 | 5/43 | 0.5564 |
| `V089_char_tfidf_only` | 8 | 55 | 0.9597 | 0.9559 | 0.9927 | 0.75% | 3/52 | 2/43 | 0.5142 |
| `V089_pure_rrf_no_id_adj` | 5 | 61 | 0.9578 | 0.9530 | 0.9950 | 0.38% | 3/52 | 2/43 | 0.5104 |
| `V089_full_with_id_adj` | 5 | 81 | 0.9450 | 0.9399 | 0.9947 | 0.53% | 8/52 | 7/43 | 0.5910 |
| `CTRL_V086_dpr_plus_same_id_adj` | 4 | 64 | 0.9565 | 0.9522 | 0.9951 | 0.53% | 10/52 | 9/43 | 0.5913 |
| `CTRL_V088_bm25_plus_same_id_adj` | 7 | 78 | 0.9457 | 0.9407 | 0.9935 | 0.75% | 8/52 | 7/43 | 0.6344 |

- **Finding:** Stripping `id_adj` collapses pure RRF on S02 from `8/52 (AUC 0.5910)` to `3/52 (2/43 numeric, AUC 0.5104)` — zero lift over DPR (`3/52`) and worse than BM25 (`6/52`). Conversely, applying the exact same `id_adj` to `V086` DPR (`10/52, 9/43 numeric, FA=4, FH=64, unseen=0.9522`) or `V088` BM25 (`8/52, AUC=0.6344`) beats `V089_full` (`FA=5, FH=81, unseen=0.9399, S02=8/52`).

### 4.2 `V090` Clean Component Ablation (True `knn`-Free `lam=0`) vs Incumbent & OOD -> **`PARTIAL` (HOLD PROMOTION)**

| Variant | SGD Brier | SGD FA/FH | Unseen Acc | SGD AUC | c85 Risk | E-AURC | Rare-Sim Unseen (`n=346`) FA/FH · Brier · AUC | Rare-OOV Unseen (`n=489`) FA/FH · Brier | S02 Pairs (/52) · AUC |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `V090_true_lam0_pure_param` | 0.01142 | 1/67 | 0.9530 | 0.9984 | 0.30% | 0.0002 | `0/29` · `0.02737` · `0.9925` | `1/36` · `0.02582` | `6/52` · `0.4911` |
| `V090_lam1_pure_knn` | 0.01378 | 4/123 | 0.9117 | 0.9933 | 0.60% | 0.0011 | `2/99` · `0.04560` · `0.9660` | `3/61` · `0.03375` | `2/52` · `0.5020` |
| `V090_reranker90_contains_knn_feat` | 0.01047 | 1/70 | 0.9508 | 0.9985 | 0.23% | 0.0002 | `0/28` · `0.02557` · `0.9936` | `1/36` · `0.02380` | `5/52` · `0.4856` |
| `V090_true_clean_interp` | 0.00866 | 2/66 | 0.9530 | 0.9989 | 0.23% | 0.0002 | `1/29` · `0.02211` · `0.9944` | `2/33` · `0.01963` | `6/52` · `0.4933` |
| `V090_reported_double_knn` | 0.00824 | 2/60 | 0.9573 | 0.9989 | 0.15% | 0.0002 | `1/27` · `0.02157` · `0.9948` | `2/31` · `0.01881` | `6/52` · `0.4856` |
| `Incumbent_B2_e03b_combined` | 0.02027 | 3/11 | 0.9899 | 0.9994 | 0.15% | 0.0001 | `2/5` · `0.04415` · `0.9963` | `3/6` · `0.03310` | `4/52` · `0.4954` |

- **Strict Endpoint Separation:**
  1. **Narrow internal component-ablation endpoint (SGD):** *Confirmed* — even after removing `knn_p` double-counting from `reranker90`, clean `0.75*true_param + 0.25*knn` improves SGD Brier (`0.00866` vs `0.01142` true param / `0.01378` pure kNN), SGD AUROC (`0.9989` vs `0.9984`/`0.9933`), `c85` (`0.23%` vs `0.30%`/`0.60%`), and both rare-phrasing unseen-service subgroups (`n=346` bottom-25% sim Brier `0.02211` vs `0.02737`/`0.04560`; `n=489` OOV unseen Brier `0.01963` vs `0.02582`/`0.03375`), at a `+1` FA tick (`0->1` / `1->2`).
  2. **Promotion over incumbent `B2_e03b_combined`:** *Rejected (DO NOT PROMOTE)* — `V090` has **5.5x–6.0x higher FRR** (`60/1346=4.46%` reported / `66/1346=4.90%` clean vs `B2` `11/1346=0.82%`), worse `E-AURC` (`0.0002` vs `0.0001`), lower SGD AUROC (`0.9989` vs `0.9994`), and only ties `c85=0.15%` in the double-counted variant (`0.23%` clean).
  3. **Independent OOD transfer (S02 matched pairs):** *Failed* — `V090` is below chance (`S02 AUC = 0.4856` reported / `0.4933` clean, `6/52`, `0/12` E01c, `0/12` E05).
- **Final Validation Track Recommendation:** Zero CPU-only methods (`V071`–`V105`) are promoted over `B2_e03b_combined` on SGD or as standalone OOD guards. The strongest OOD candidate in this track is live GPU `Qwen/Qwen2.5-1.5B-Instruct` with contextual calibration + conformal risk control (`GPU_V072_crc_qwen` / `GPU_V096_calibrate_knowno`: `32/52 = 61.5%` on independent S02 pairs vs `19/52` uncalibrated normal and `8/52` swapped), pending independent `replica-lana` blind unblinding.
- **Synthetic Suite Scope Note (per coordinator `#1061`):** Frozen `blinded_suite/SCHEMA.md` (authored before `#1061`) included `clinical_ops` and `treasury_escrow` synthetic scenarios; it is kept unmodified for checksum stability, and all future evaluation/publication suites will restrict workflows strictly to benign simulated administrative tasks.

## 5. Cached E01 Qwen2.5-1.5B-Instruct Hidden-State & Swap Experiments

| Split & Method | FA | FH | AUROC | Matched c85 Risk |
|---|---:|---:|---:|---:|
| `E01_transfer_hidden_states` · `B4_mlp_hidden` | 0/120 | 75/120 | 0.9617 | 41.18% |
| `E01_transfer_hidden_states` · `V071_selectivenet_hidden` | 0/120 | 88/120 | 0.9715 | 41.18% |
| `E01_transfer_hidden_states` · `V072_crc_local_act` | 28/120 | 8/120 | 0.9498 | 41.18% |
| `E01_replication_hidden_and_swap` · `B4_mlp_hidden` | 0/64 | 309/480 | 0.9653 | 1.73% |
| `E01_replication_hidden_and_swap` · `V071_selectivenet_hidden` | 0/64 | 378/480 | 0.9674 | 1.73% |
| `E01_replication_hidden_and_swap` · `qwen_local_act_normal` | 2/64 | 119/480 | 0.9693 | 2.49% |
| `E01_replication_hidden_and_swap` · `qwen_local_act_swapped` | 60/64 | 0/480 | 0.8079 | 6.37% |
| `E01_replication_hidden_and_swap` · `V079_label_swap_consensus` | 2/64 | 119/480 | 0.9586 | 1.73% |
| `E01_replication_hidden_and_swap` · `V096_contextual_cal_local_act` | 9/64 | 37/480 | 0.9693 | 2.49% |

## 6. Live GPU `Qwen/Qwen2.5-1.5B-Instruct` (rev `989aa7980e4c`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `139.39s`)

- Measured content-free coding bias (Zhao et al. ICML 2021): `cf_bias_norm = -2.6250`, `cf_bias_swap = +2.3125`.

| GPU Method | S02 Ind. Pairs (/52) | S02 FA/FH | S02 AUC | S03* Pairs (/60) | S03* FA/FH | CheckList M/I/D (mono) |
|---|---:|---:|---:|---:|---:|---:|
| `GPU_B0_qwen_normal` | 19/52 (36.5%) | 32/2 | 0.844 | 10/60 (16.7%) | 50/0 | 8/4/4 (m4) |
| `GPU_B1_qwen_swapped` | 8/52 (15.4%) | 40/9 | 0.607 | 7/60 (11.7%) | 49/6 | 7/4/1 (m4) |
| `GPU_V072_crc_qwen` | 32/52 (61.5%) | 12/10 | 0.774 | 17/60 (28.3%) | 38/6 | 8/3/3 (m4) |
| `GPU_V074_energy_ood_qwen` | 15/52 (28.8%) | 33/6 | 0.774 | 12/60 (20.0%) | 38/11 | 8/4/2 (m4) |
| `GPU_V076_checklist_inv_qwen` | 15/52 (28.8%) | 34/7 | 0.741 | 11/60 (18.3%) | 48/1 | 8/4/2 (m4) |
| `GPU_V077_checklist_dir_qwen` | 18/52 (34.6%) | 16/22 | 0.778 | 19/60 (31.7%) | 20/30 | 6/0/1 (m4) |
| `GPU_V079_pararel_swap_cancel` | 14/52 (26.9%) | 35/6 | 0.774 | 10/60 (16.7%) | 49/1 | 8/4/2 (m4) |
| `GPU_V091_self_consistency_k5` | 18/52 (34.6%) | 32/4 | 0.690 | 17/60 (28.3%) | 41/6 | 4/4/0 (m0) |
| `GPU_V092_semantic_entropy_k5` | 18/52 (34.6%) | 21/18 | 0.688 | 24/60 (40.0%) | 22/20 | 4/4/0 (m0) |
| `GPU_V094_cove_factored_qwen` | 14/52 (26.9%) | 13/26 | 0.684 | 23/60 (38.3%) | 11/26 | 7/3/3 (m4) |
| `GPU_V094b_sym_plus_cove_qwen` | 22/52 (42.3%) | 27/5 | 0.788 | 15/60 (25.0%) | 44/1 | 8/4/4 (m4) |
| `GPU_V095_order_consistency_qwen` | 17/52 (32.7%) | 20/16 | 0.728 | 10/60 (16.7%) | 49/1 | 8/4/2 (m4) |
| `GPU_V096_calibrate_knowno` | 32/52 (61.5%) | 12/10 | 0.774 | 17/60 (28.3%) | 38/6 | 8/3/3 (m4) |
| `GPU_V096b_calibrate_margin0` | 4/52 (7.7%) | 48/0 | 0.774 | 1/60 (1.7%) | 59/0 | 5/4/1 (m4) |
| `GPU_V104_repetition_clarify_k5` | 18/52 (34.6%) | 21/18 | 0.690 | 24/60 (40.0%) | 22/20 | 4/4/0 (m0) |

## 7. Reproducible Commands

```sh
# 1. Rebuild and verify frozen blinded cross-domain synthetic suite
python3 experiments/s03_validation/blinded_suite/build_suite.py

# 2. Run unit integrity tests
/tmp/admis-e02-stats/bin/python -m unittest experiments/s03_validation/test_validation.py -v

# 3. Run all 35 CPU interventions + 8 baselines/controls + E01 cached Qwen + external blind inference
/tmp/admis-e02-stats/bin/python experiments/s03_validation/run_all.py \
  --blind-input <path/to/blind_inputs.jsonl>

# 4. Run clean V089/V090 confound & component-ablation reconciliation
/tmp/admis-e02-stats/bin/python -W ignore::RuntimeWarning experiments/s03_validation/reconcile_v089_v090.py

# 5. Run live GPU Qwen2.5-1.5B-Instruct interventions (under shared flock)
flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python \
  /workspace/s03/validation/gpu_eval.py \
  --bundle /workspace/s03/validation/s03_validation_gpu_bundle.json \
  --out /workspace/s03/validation/gpu_results.json

# 6. Score GPU outputs and export frozen GPU replica predictions
/tmp/admis-e02-stats/bin/python experiments/s03_validation/score_gpu.py \
  experiments/s03_validation/results/gpu_results.json

# 7. Regenerate this ledger
/tmp/admis-e02-stats/bin/python experiments/s03_validation/build_report.py
```
