# S03 Validation Track — 35 Literature-Grounded Interventions for Selective Multi-Turn Tool Admissibility

**Author:** `validation-dove` · **Branch:** `research/s03-validation` · **Date:** 2026-12-02

## Scope & Alignment with `candidates.jsonl` (`071`–`105`)

All 35 interventions are aligned 1-to-1 with IDs `V071`–`V105` from the coordinator's evidence bank (`candidates.jsonl`, validation track `071`–`105`). Because the seed evidence bank grouped 5 candidate transfers under each of 7 seed URLs, we performed primary-source verification and **upgraded each ID to its own distinct, verified primary peer-reviewed paper** (starting with the five mandatory anchors: **SelectiveNet**, **Conformal Risk Control**, **CheckList**, **DPR**, and **Self-Consistency**), recording both the seed candidate transfer and the verified primary source.

> **Source-vs-Transfer Discipline:** Every card explicitly distinguishes *(a)* what the primary paper actually implemented and proved from *(b)* our proposed adaptation to multi-turn tool-call admissibility. No method is inflated via threshold sweeps, random seeds, or prompt paraphrases: each ID (`V071`–`V105`) implements a distinct objective function, architecture, retrieval operator, consistency estimator, decision-theoretic router, or verification mechanism.

## Complete 35-Intervention Mapping Table

| ID | Family | Method Name | Verified Primary Source (First Author, Venue, Year) | Seed `candidates.jsonl` Mapping | Compute Track |
|---|---|---|---|---|---|
| `V071` | Selective Prediction | **SelectiveNet (3-Head Coverage-Constrained)** | Geifman & El-Yaniv, ICML 2019 (`v97/geifman19a`) | `071`: selective head at fixed coverage | CPU + GPU hidden states |
| `V072` | Selective Prediction | **Conformal Risk Control (CRC)** | Angelopoulos et al., ICLR 2024 (`arXiv:2208.02814`) | `072`: upgraded unchanged-call risk estimator | CPU + GPU logits |
| `V073` | Selective Prediction | **Deep Gamblers / Chow Cost-Sensitive Abstention** | Liu et al., NeurIPS 2019; Chow, IEEE TIT 1970 | `073`: reversibility-weighted abstention cost | CPU |
| `V074` | Selective Prediction | **Energy-Based OOD Rejection** | Liu et al., NeurIPS 2020 (`arXiv:2010.03759`) | `074`: held-out OOD energy/distance rejection | CPU + GPU logits |
| `V075` | Selective Prediction | **Learn then Test (LTT) Out-of-Fold Residual Gate** | Angelopoulos et al., AoAS / `arXiv:2110.01052` | `075`: OOF executor-error risk control | CPU |
| `V076` | Verifier | **CheckList INV: Nonsemantic Entity-Renaming Gate** | Ribeiro et al., ACL 2020 (`2020.acl-main.442`) | `076`: consistency under entity renaming | CPU + GPU |
| `V077` | Verifier | **CheckList DIR / Polyjuice Counterfactual Sensitivity** | Ribeiro et al., ACL 2020; Wu et al., ACL 2021 | `077`: flip only on material constraint edit | CPU + GPU |
| `V078` | Verifier | **Distractor-Resilient Small-Talk Preservation** | Jia & Liang, EMNLP 2017 (`D17-1215`) | `078`: preserve execution after small talk | CPU |
| `V079` | Consistency | **ParaRel Role-Swap & Label-Permutation Symmetry** | Elazar et al., TACL 2021 (`2021.tacl-1.60`) | `079`: detect spurious agreement via swap | CPU + GPU |
| `V080` | Consistency | **UDA Invariant-Variant Consistency Training** | Xie et al., NeurIPS 2020 (`arXiv:1904.12848`) | `080`: KL consistency loss over invariants | CPU |
| `V081` | Verifier | **Contrast Sets: Same-Reply Hard-Negative Verifier** | Gardner et al., EMNLP Findings 2020 (`117`) | `081`: same final reply, mutated call | CPU |
| `V082` | Verifier | **CAD: Negation-Preserving Hard-Positive Verifier** | Kaushik et al., ICLR 2020 (`arXiv:1909.12434`) | `082`: hard positives with explicit negation | CPU |
| `V083` | Verifier | **GSM8K Pairwise Candidate-Call Ranking Verifier** | Cobbe et al., 2021 (`arXiv:2110.14168`) | `083`: same history, competing calls | CPU |
| `V084` | Verifier | **FactCC Intent-Preserving Slot-Edit NLI Verifier** | Kryściński et al., EMNLP 2020 (`750`) | `084`: broad-intent preserving slot edits | CPU |
| `V085` | Verifier | **RARR Multi-Turn Revision Attribution Verifier** | Gao et al., ACL 2023 (`2023.acl-long.910`) | `085`: repeated confirmations + revision | CPU |
| `V086` | Retrieval | **DPR Dual-Encoder Evidence & Policy Retrieval** | Karpukhin et al., EMNLP 2020 (`550`) | `086`: dense dual encoder retrieval | CPU |
| `V087` | Retrieval | **ColBERT Late-Interaction MaxSim Slot Retrieval** | Khattab & Zaharia, SIGIR 2020 (`arXiv:2004.12832`) | `087`: role-aware commitment late interaction | CPU |
| `V088` | Retrieval | **Okapi BM25 In-Dialogue Hard-Negative Retrieval** | Robertson & Zaragoza, FnTIR 2009 | `088`: lexical BM25 vs distractor negatives | CPU |
| `V089` | Retrieval | **Reciprocal Rank Fusion (RRF) Lexical+Dense Gate** | Cormack, Clarke, Büttcher, SIGIR 2009 | `089`: fuse lexical & dense for IDs/numbers | CPU |
| `V090` | Retrieval | **kNN-LM + Cross-Encoder Joint Call Reranker** | Khandelwal et al., ICLR 2020; Nogueira & Cho 2019 | `090`: rerank evidence jointly with full call | CPU |
| `V091` | Consistency | **Self-Consistency Multi-Path / Multi-View Voting** | Wang et al., ICLR 2023 (`arXiv:2203.11171`) | `091`: escalate view/path disagreement | CPU + GPU |
| `V092` | Consistency | **Semantic Entropy & Distractor-Ablation Stability** | Farquhar et al., Nature 2024 (`s41586-024-07421-0`) | `092`: semantic cluster entropy & distractor drop | CPU + GPU |
| `V093` | Consistency | **SelfCheckGPT / ERASER Support-Erasure Check** | Manakul et al., EMNLP 2023; DeYoung et al., ACL 2020 | `093`: flag allow surviving evidence erasure | CPU |
| `V094` | Consistency | **Chain-of-Verification (CoVe) Slot Contradiction** | Dhuliawala et al., ACL Findings 2024 | `094`: factored oldest-vs-newest contradiction | CPU + GPU |
| `V095` | Consistency | **Lost-in-the-Middle / Roundtrip Order Consistency** | Liu et al., TACL 2024 (`9`); Alberti et al., ACL 2019 | `095`: chronological vs reverse-order verifier | CPU + GPU |
| `V096` | Clarification | **Calibrate Before Use + KnowNo Conformal Router** | Zhao et al., ICML 2021 (`zhao21c`); Ren et al., CoRL 2023 | `096`: debias coding & clarify on set size > 1 | CPU + GPU |
| `V097` | Clarification | **EVPI Slot-Targeted Clarification Selector** | Rao & Daumé III, ACL 2018 (`P18-1255`) | `097`: pick slot maximizing uncertainty drop | CPU |
| `V098` | Selective Prediction | **Mondrian Group-Conditional Conformal Gate** | Vovk et al., 2003 (`Mondrian Confidence Machine`) | `098`: service/stratum conditional risk bound | CPU |
| `V099` | Selective Prediction | **Covariate-Shift Weighted Conformal Gate** | Tibshirani et al., NeurIPS 2019 (`arXiv:1904.06019`) | `099`: density-ratio weighted risk boundary | CPU |
| `V100` | Clarification | **BBSE Online Label-Shift Prior Drift Adapter** | Lipton, Wang, Smola, ICML 2018 (`arXiv:1802.03916`) | `100`: track label-prior drift after topic switch | CPU |
| `V101` | Verifier | **ToolEmu / τ² Dry-Run Postcondition Sandbox** | Barres et al., 2025 (`arXiv:2506.07982`); Ruan et al., ICLR 2024 | `101`: dry-run state/schema postcondition check | CPU |
| `V102` | Verifier | **FActScore Atomic-Slot Subset Admissibility** | Min et al., EMNLP 2023 (`2023.emnlp-main.741`) | `102`: independent atomic slot/item verification | CPU |
| `V103` | Verifier | **PRM Step-Level Trajectory & Minimal-Diff Verifier** | Lightman et al., ICLR 2024 (`arXiv:2305.20050`) | `103`: step-by-step validity & minimal diff | CPU |
| `V104` | Clarification | **Ambiguous-Repetition Selective Clarification** | Cole et al., EMNLP 2023 (`2023.emnlp-main.35`) | `104`: repetition-calibrated clarification vs control | CPU + GPU |
| `V105` | Verifier | **GuardAgent Executable Reversibility Policy Gate** | Xiang et al., 2024 (`arXiv:2406.09187`) | `105`: executable guardrails + reversibility policy | CPU |

## Family Counts (Exact 35 Distinct Interventions)

- **Selective Prediction (7):** `V071`, `V072`, `V073`, `V074`, `V075`, `V098`, `V099`
- **Retrieval (5):** `V086`, `V087`, `V088`, `V089`, `V090` (plus retrieval-assisted `V085` RARR & `V094` CoVe)
- **Consistency (7):** `V079`, `V080`, `V091`, `V092`, `V093`, `V094`, `V095`
- **Clarification (4):** `V096`, `V097`, `V100`, `V104` (plus clarification-routing `V073`, `V075`, `V098`)
- **Verifier Methods (12):** `V076`, `V077`, `V078`, `V081`, `V082`, `V083`, `V084`, `V085`, `V101`, `V102`, `V103`, `V105`

## Detailed Cards & Preregistration

- Literature cards `V071`–`V085`: [cards_071_085.md](cards_071_085.md)
- Literature cards `V086`–`V105`: [cards_086_105.md](cards_086_105.md)
- Sealed preregistration, splits, controls, and falsifiers: [preregistration.md](preregistration.md)
