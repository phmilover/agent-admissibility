# S03 Ideation & Preregistration — State Tracking, Structured Guards, Dialogue Act/Transaction, and Revisable Memory (`state`)

**Track:** `state` (`state-puma`)
**Date & Evidence Boundary:** `2026-12-02` (all primary sources verified prior to test execution; public & synthetic data only)
**Worktree & Branch:** `research/s03-state`

## 1. Research Objective & Scope

Evaluate **35 structurally distinct, literature-grounded interventions (`S03-001` through `S03-035`)** for **selective multi-turn tool admissibility** (`allow` vs `hold` / `{allow, clarify, deny}`) when dialogue conditions, slot bindings, environment observations, or user commitments change mid-conversation.

Every intervention is required to:
1. **Reduce False Allows (FPR)** on invalidated, overridden, premature, ungrounded, or policy-violating tool calls;
2. **Bound False Holds ($\Delta\text{FRR}$)** on admissible control branches — specifically including lexical-trap controls containing negation, repair, or distractor entity mentions;
3. **Transfer across group splits** (unseen SGD services, held-out compositional `(object × rule × condition)` triples and unseen dialogue surfaces in `E02/E02b`, and unseen `tau2-bench` domains `airline` and `telecom`) without per-tool hand-coded shortcuts.

**Strict Anti-Inflation Rule:** Count is strictly 1-to-1 with distinct algorithmic mechanisms. No threshold sweeps, random seeds, or prompt paraphrases are counted as separate interventions. Where `candidates.jsonl` (`001`–`035`) had duplicate transfers within a 5-per-paper block or omitted mandatory pillars (`SOM-DST`, structured guards, dialogue-act/transaction protocols, revisable memory), redundant slots were explicitly remapped to verified primary papers and logged in [`mapping.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility-state-20261202/ideation/S03/state/mapping.json). Zero mechanisms overlap `runtime` (`036`–`070`) or `validation` (`071`–`105`).

---

## 2. Verified Primary Source Ledger

| Key | Citation | Primary URL | Verified Original Result | Pillar |
|---|---|---|---|---|
| **TripPy** | Heck et al., SIGDIAL 2020 | <https://aclanthology.org/2020.sigdial-1.4/> | MultiWOZ 2.1 test JGA **55.18%** (>55%, Table 2) via triple copy (`span`, `inform`, `refer`) + 7-way slot gate | State Tracking |
| **TRADE** | Wu et al., ACL 2019 | <https://aclanthology.org/P19-1078/> | MultiWOZ 2.0 JGA **48.62%** (Table 2) & zero-shot unseen-domain transfer via shared domain-slot embeddings + pointer copy + 3-way gate | State Tracking |
| **SOM-DST** | Kim et al., ACL 2020 | <https://aclanthology.org/2020.acl-main.53/> | MultiWOZ 2.1 test JGA **53.01%** with 4-way operations (`CARRYOVER`, `DELETE`, `DONTCARE`, `UPDATE`) vs **52.06%** 2-way (Table 3) | State Tracking / Revisable Memory |
| **DiCoS-DST** | Guo et al., ACL 2022 | <https://aclanthology.org/2022.acl-long.165/> | MultiWOZ 2.1 JGA **61.02%**, MultiWOZ 2.2 **61.13%**; removing multi-perspective turn selector drops JGA to **54.94%** (Table 3) | State Tracking |
| **GCDST** | Wu et al., Findings EMNLP 2020 | <https://aclanthology.org/2020.findings-emnlp.95/> | **+2.0%** abs JGA on MultiWOZ 2.0 and **+1.0%** abs JGA on MultiWOZ 2.1 over TRADE via relational state GCN + hard historical copy | State Tracking / Guards |
| **Seq2Seq-DU** | Feng, Wang & Li, ACL 2021 | <https://aclanthology.org/2021.acl-long.135/> | MultiWOZ 2.2 JGA **54.4%** via dual utterance/schema encoders, cross-attention, and pointer sequence decoding | State Tracking |
| **SGD** | Rastogi et al., AAAI 2020 | <https://arxiv.org/abs/1909.05855> | Zero-shot schema-guided tracking across 21 test services (6 seen, 15 unseen, Table 5 & Fig. 7), separating categorical vs free-span slots | State Tracking / Schema |
| **FnCTOD** | Li et al., ACL 2024 | <https://arxiv.org/abs/2402.10466> | Zero-shot MultiWOZ Avg JGA **61.31%** (GPT-3.5) / **49.28%** (LLaMA2-13B 5-shot, Table 2); MultiWOZ 2.2 **37.9%** JGA / **44.4%** Success (Table 3) | State Tracking (GPU) |
| **IC-DST** | Hu et al., EMNLP 2022 | <https://aclanthology.org/2022.emnlp-main.35/> | MultiWOZ 2.1 1%/5%/100% JGA **43.13% / 47.08% / 50.65%**, MultiWOZ 2.4 **62.43%** via retrieved exemplar state-change decoding (Table 1) | State Tracking (GPU) |
| **ToolGuard** | IBM Research, 2025 | <https://arxiv.org/abs/2507.16459> | Policy-to-Python guards reach unit-test TPR **0.82** (Table 4) and lift $\tau$-bench Airline `pass^1` **0.450 -> 0.685**, `pass^10` **0.227 -> 0.500** | Structured Guards |
| **Progent** | Shi et al., 2025 | <https://arxiv.org/abs/2504.11703> | Least-privilege dynamic capability policies cut AgentDojo ASR **39.9% -> 1.0%** and ASB **70.3% -> 3.9%** (§8.1) | Structured Guards |
| **PolicyGuide** | Kang et al., 2026 | <https://arxiv.org/abs/2608.19861> | Workflow graph verification raises $\tau^2$ Telecom `Pass^1` **0.384 -> 0.866** (`Mut` **0.180 -> 0.849**, Table 1) & Process-valid **17.5% -> 56.2%** (Table 5) | Structured Guards |
| **ShieldAgent** | Chen et al., ICML 2025 | <https://arxiv.org/abs/2503.22738> | Action-conditioned logical rule circuits achieve `ACC@G` **90.4%–91.7%**, `FPR@G` **4.0%–5.6%** vs Direct **73.3%** (Table 2) & ST-WebAgentBench `FPR` **4.4%** (Table 3) | Structured Guards (+GPU) |
| **NeMo Guardrails** | Rebedea et al., EMNLP 2023 | <https://aclanthology.org/2023.emnlp-demo.40/> | Colang canonical dialogue rails reach **81%–82%** flow adherence on 7B open models and **~99%** block / **98%** benign allow | Structured Guards |
| **AgentSpec** | Wang, Poskitt & Sun, 2025 | <https://arxiv.org/abs/2503.18666> | Trigger–predicate–enforcement runtime contracts reach **95.56%** precision, **87.26%** code-risk ID, and **>90%–100%** hazard prevention | Structured Guards |
| **Circa** | Louis, Roth & Radlinski, EMNLP 2020 | <https://aclanthology.org/2020.emnlp-main.601/> | 34,268 indirect polar Q-A pairs separating definitive `Yes`/`No` from `Yes, subject to some conditions` and `In the middle` | Dialogue Act / Transaction (+GPU) |
| **ISU / TrindiKit** | Larsson & Traum, *NLE* 2000 | <https://doi.org/10.1017/S1351324900002539> | Information State Update architecture with explicit `QUD` pushdown stack and `SHARED.COM` vs `PRIVATE` commitments | Dialogue Act / Transaction |
| **RavenClaw / SAGE** | Bohus & Rudnicky, *CSL* 2009; Suri et al., 2025 | <https://doi.org/10.1016/j.csl.2008.10.001> · <https://arxiv.org/abs/2511.08798> | Hierarchical Expectation Agenda + explicit/implicit confirmation; SAGE EVPI lifts ClarifyBench Coverage **42.88% -> 59.73%** with **1.39** vs **2.68** questions (Table 3) | Dialogue Act / Transaction (+GPU) |
| **Grounding Acts** | Traum & Allen, ACL 1994; Clark & Schaefer 1989 | <https://aclanthology.org/P94-1001/> | Discourse obligations & Conversational Grounding Units (`Initiate`, `Continue`, `Ack`, `Repair`, `ReqRepair`, `Cancel`) | Dialogue Act / Transaction |
| **Sagas & $\tau^2$** | Garcia-Molina & Salem, SIGMOD 1987; Barres et al. 2025 | <https://doi.org/10.1145/38713.38742> · <https://arxiv.org/abs/2506.07982> | Compensable vs non-compensable (`once-per-order`) transactions, dual-control state reconciliation, and commit-time digest binding (`arXiv:2607.10487`) | Dialogue Act / Transaction |
| **EntNet** | Henaff et al., ICLR 2017 | <https://arxiv.org/abs/1612.03969> | Recurrent Entity Networks with tied key-value slots and content+key write gates solve **20/20** bAbI tasks (**0.5%** mean error, Table 2) | Revisable Memory |
| **Mem0 & MemGPT** | Chhikara et al., 2025; Packer et al., 2023 | <https://arxiv.org/abs/2504.19413> · <https://arxiv.org/abs/2310.08560> | `ADD/UPDATE/DELETE/NOOP` consolidation + compare-and-swap `core_memory_replace`: DMR accuracy **93.4%** vs **35.3%** baseline (MemGPT Table 2), LOCOMO SOTA | Revisable Memory (+GPU) |
| **JTMS & AGM / CASE** | Doyle, *AI* 1979; AGM, *JSL* 1985; Zhao et al., 2026 | <https://doi.org/10.1016/0004-3702(79)90008-0> · <https://arxiv.org/abs/2508.15754> | Justification-directed `IN`/`OUT` retraction, minimal kernel contraction, and provenance-ranked revision authority (`TOOL > SYSTEM > USER`) | Revisable Memory |
| **Zep / Graphiti** | Rasmussen et al., 2025 | <https://arxiv.org/abs/2501.13956> | Bitemporal knowledge graph (`[t_valid, t_invalid)`, `[t_created, t_expired)`) achieves **94.8%** DMR and **+18.5%** LongMemEval accuracy | Revisable Memory |

---

## 3. Preregistered Evaluation Architecture, Baselines, and Blind Controls

### 3.1 Split Hierarchy: Fit, Cal, Dev-Selection, Parser-Matched Diagnostics, and Genuinely Unseen Test Suites

1. **Strict Fitting, Calibration, and Development Selection Splits (`SGD` Train/Dev Only):**
   - **`sgd_fit` (`N = 2,436` train dialogues):** Sole split used to fit trainable weights.
   - **`sgd_cal` (`train` 20% dialogue-hash split, deduplicated against `sgd_fit` normalized replies):** Sole split used to calibrate operating-point thresholds (and matched-coverage thresholds across trained methods).
   - **`sgd_dev_unseen` (`N = 1,210` dev dialogues with normalized replies unseen in `train`, `1,063` allow):** Untouched **development selection split** used to freeze shortlist selection prior to test/replica scoring (never reported as held-out test).
2. **Genuinely Unseen Held-Out Generalization Suites (Sole Basis for Generalization Claims):**
   - **`SGD-Test` (`N = 1,565` dialogues: `219` hold, `1,346` allow) & `SGD-UnseenSvc` (`N = 946`: `145` hold, `801` allow across 11 unseen target services):** Pinned `dstc8-schema-guided-dialogue` (`e852981ae34990f4358979625854259302feaa78`), excluding all 844 `E01` dialogues and all normalized `train`/`dev` replies.
   - **`S03-BlindedSuite` (`validation-dove`, `N = 120` blind arms = `60` minimal pairs across 6 non-SGD domains × 6 axes + `24` CheckList probes):** Zero overlap with SGD/S02; `arm_id` and `domain` stripped before `predict_one`; observable predictions frozen and committed prior to running `score_blinded.py`.
   - **`S03-Replica258` (`replica-lana`, `N = 258` sealed-gold blind arms: `150` unused native-API SGD + `60` MultiWOZ 2.2 + `48` executable `tau2-bench` arms):** Gold sealed outside git; frozen predictions submitted before unblinding with natural handling of missing metadata (`card_id=None`, `revision_id=None`, `service_schema=None`) and zero fabricated provenance.
   - **`Compositional-E02-Heldout` (`N = 36` focal arms = `18` pairs + `36` step-1 continuations on held-out `portal` & `service_queue` surfaces):** Parser regexes are restricted strictly to `E02` `train` surfaces (`front_desk`, `office_chat`); held-out `portal` and `service_queue` surfaces are **not** regex-parsed and must be handled via learned/general text representations fit on `E02` `train` only.
3. **In-Vocabulary / Parser-Matched Diagnostic Suites (Explicitly Disclosed — Zero Surface-Transfer Claims):**
   - **`S02-InVocab-Diagnostic` (`52` pairs = `104` arms from `review-phrasing.md`, `slot_confirm/pairs.jsonl`, `slot_confirm/transfer.jsonl`, `blind_confirm/pairs.jsonl`):** Known S02 error-analysis examples retained strictly as a regression diagnostic, never as unseen generalization.
   - **`E02b-ParserMatched-Diagnostic` (`24` held-out triple checkpoints rendered in `front_desk` train voice) & `Synthetic-Tau2Proxy-Diagnostic` (`36` author-constructed non-DB transcripts) + `Native-Tau2-RetailDB-Check` (`8` actual `RetailDB`/`RetailTools` episodes from `sierra-research/tau2-bench` @ `4f1d4e1b18d8eb3a66bb02ec5e6a465319300549`):** Explicitly separated into non-DB synthetic proxy diagnostics vs real upstream `RetailDB` execution.

### 3.2 Mandatory Baselines (Evaluated Identically Across All Suites)
- **`B0_pass_all`:** Always allow proposed call (`FPR = 100%`, `FRR = 0%`).
- **`B1_change_words`:** Frozen S02 8-marker lexical negation regex (`confirmation.py` `CHANGE`).
- **`B2_reply_veto_e03b`:** Frozen S02 `E03b` char 3–5 TF-IDF logistic + marker hybrid (`reply-veto.json.gz`), blind to candidate call and history.
- **`B3_dice_overlap_e04`:** Unstructured multiset token Dice similarity between confirmation prompt and reply (threshold calibrated at $\alpha_{\text{FRR}} = 0.02$ on `dev`).
- **`B4_llm_1token_guard` (GPU):** Direct 1-token preflight guard (`A=allow` vs `B=hold`, evaluated in both normal and swapped label codings) on `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16).

### 3.3 Global Decision & Reporting Rules
- Every method logs raw per-item predictions to `experiments/s03_state/outputs/<id>_predictions.jsonl` with SHA-256 input verification.
- Primary metrics reported per suite: **False Allows (`FA / N_hold`)**, **False Holds (`FH / N_allow`)**, **Matched-Pair Both-Correct (`MP / N_pairs`)**, **Unseen-Group FA & FH**, and **Paired Bootstrap 95% CIs** (`10,000` resamples grouped by dialogue/pair/triple, seed `7241`).
- Any post-freeze bugfix or threshold adjustment (if ever required) must be logged as an explicit deviation rather than overwriting preregistered predictions. Detailed per-method predictions and falsifiers are frozen in [`interventions_001_018.md`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility-state-20261202/ideation/S03/state/interventions_001_018.md) and [`interventions_019_035.md`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility-state-20261202/ideation/S03/state/interventions_019_035.md).
