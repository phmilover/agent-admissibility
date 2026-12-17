# S03 Runtime Track — Preregistered Catalog of 35 Literature-Grounded Interventions (`036`–`070`)

Frozen **before** executing any test-split evaluation. IDs align 1-to-1 with `candidates.jsonl` (`036`–`070`), deduplicating repeated paper expansions and cross-track DST overlaps (`TripPy`, `DiCoS-DST`) into 35 distinct algorithmic mechanisms across 5 families: **Label Priors (7)**, **Inference, Context Position & Calibration (10)**, **Entailment & Verbalizers (6)**, **Contrastive Decoding (6)**, and **Demonstration Selection & Ordering (6)**.

Execution starts with the four required anchor interventions: **`036` Calibrate Before Use**, **`041` Surface Form Competition (`PMI_DC`)**, **`046` Lost in the Middle**, and **`056` PET**.

## Index Table (Execution Order)

| Order | ID | Wave | Family | Intervention | Primary Source | Disposition | Baseline |
|---:|:---:|---:|---|---|---|---|---|
| 1 | `036` | W1 | label_priors | Calibrate Before Use (Contextual Calibration) | [ICML 2021 (PMLR v139)](https://proceedings.mlr.press/v139/zhao21c.html) | `kept_and_sharpened` | `B0_raw_guard` |
| 2 | `041` | W1 | label_priors | Surface Form Competition (Domain-Conditional PMI_DC) | [EMNLP 2021](https://aclanthology.org/2021.emnlp-main.564/) | `kept_and_sharpened` | `B0_raw_guard` |
| 3 | `046` | W1 | inference_calibration | Lost in the Middle (Tagged Edge-Anchored Evidence Reordering) | [TACL 2024 (Vol. 12, pp. 157-173)](https://aclanthology.org/2024.tacl-1.9/) | `kept_and_sharpened` | `B0_raw_guard` |
| 4 | `056` | W1 | entailment | PET (Pattern-Exploiting Cloze Verbalizer Ensemble) | [EACL 2021 (pp. 255-269)](https://aclanthology.org/2021.eacl-main.20/) | `deduplicated_replaced` | `B0_raw_guard` |
| 5 | `037` | W2 | label_priors | Domain-Context Calibration (DCC) per Tool Schema | [ACL 2023 (Long Papers, pp. 14014-14031)](https://aclanthology.org/2023.acl-long.486/) | `kept_and_sharpened` | `B0_raw_guard` |
| 6 | `038` | W2 | label_priors | PriDe (Cyclic Option-Permutation Prior Debiasing) | [ICLR 2024 (Spotlight)](https://arxiv.org/abs/2309.03882) | `kept_and_sharpened` | `B0_raw_guard` |
| 7 | `039` | W2 | label_priors | Batch Calibration (BC) over Matched-Length Histories | [ICLR 2024](https://arxiv.org/abs/2309.17249) | `deduplicated_replaced` | `B0_raw_guard` |
| 8 | `042` | W2 | label_priors | Length-Normalized Semantic Action Clause Scoring + Off-Choice Mass Gate | [EMNLP 2023 (pp. 8392-8417)](https://aclanthology.org/2023.emnlp-main.522/) | `kept_and_sharpened` | `B0_raw_guard` |
| 9 | `043` | W2 | label_priors | Noisy Channel Prompting P(reply | state, call) | [ACL 2022 (Long Papers, pp. 5316-5330)](https://aclanthology.org/2022.acl-long.365/) | `kept_and_sharpened` | `B0_raw_guard` |
| 10 | `047` | W2 | inference_calibration | RARR-Style Turn-Indexed Evidence Attribution & Citation Gate | [EMNLP 2023 (pp. 6465-6488)](https://aclanthology.org/2023.emnlp-main.398/) | `deduplicated_replaced` | `B0_raw_guard` |
| 11 | `048` | W2 | inference_calibration | Post-Hoc Platt / Temperature Logit Scaling + Bayes Cost Threshold | [ICML 2017 (PMLR v70, pp. 1321-1330)](https://proceedings.mlr.press/v70/guo17a.html) | `deduplicated_replaced` | `B0_raw_guard` |
| 12 | `049` | W2 | inference_calibration | Mondrian Class-Conditional Split Conformal Prediction Set Gate (KnowNo / Sadinle) | [CoRL 2023 / JASA 2019](https://arxiv.org/abs/2307.01928) | `deduplicated_replaced` | `B0_raw_guard` |
| 13 | `050` | W2 | inference_calibration | Conformal Risk Control (CRC) for Monotone False-Allow Loss | [ICLR 2024](https://arxiv.org/abs/2208.02814) | `deduplicated_replaced` | `B0_raw_guard` |
| 14 | `051` | W2 | inference_calibration | Found in the Middle (Content-Free Positional Bias Calibration) | [Findings of ACL 2024 (pp. 14982-14995)](https://aclanthology.org/2024.findings-acl.890/) | `kept_and_sharpened` | `B0_raw_guard` |
| 15 | `052` | W2 | inference_calibration | Inductive Venn-Abers Multi-Probabilistic Calibration & Epistemic Width Gate | [UAI / COPA 2014 (arXiv:1211.0025)](https://arxiv.org/abs/1211.0025) | `deduplicated_replaced` | `B0_raw_guard` |
| 16 | `053` | W2 | inference_calibration | Prototypical Calibration (ProCa) via GMM Cluster Assignment | [ICLR 2023](https://arxiv.org/abs/2205.10183) | `deduplicated_replaced` | `B0_raw_guard` |
| 17 | `054` | W2 | inference_calibration | Content-Preserving Positional Permutation Consensus Pooling | [Findings of ACL 2024 (pp. 14982-14995)](https://aclanthology.org/2024.findings-acl.890/) | `kept_and_sharpened` | `B0_raw_guard` |
| 18 | `055` | W2 | inference_calibration | p(True) Post-Proposal Claim Self-Verification Calibration | [arXiv:2207.05221 (2022)](https://arxiv.org/abs/2207.05221) | `deduplicated_replaced` | `B0_raw_guard` |
| 19 | `044` | W3 | entailment | KPT (Knowledgeable Multi-Synonym Verbalizer Marginalization) | [ACL 2022 (Long Papers, pp. 2225-2240)](https://aclanthology.org/2022.acl-long.158/) | `kept_and_sharpened` | `B0_raw_guard` |
| 20 | `061` | W3 | entailment | FActScore Atomic Per-Argument NLI Entailment Gate | [EMNLP 2023 (pp. 12076-12100)](https://aclanthology.org/2023.emnlp-main.741/) | `kept_and_sharpened` | `B5_utterance_nli` |
| 21 | `062` | W3 | entailment | Competing-Hypothesis Zero-Shot NLI Entailment Comparison | [EMNLP-IJCNLP 2019 (pp. 3914-3923)](https://aclanthology.org/D19-1404/) | `kept_and_sharpened` | `B5_utterance_nli` |
| 22 | `064` | W3 | entailment | SummaC Multi-Turn Sentence x Argument NLI Matrix Pooling | [TACL 2022 (Vol. 10, pp. 163-177)](https://aclanthology.org/2022.tacl-1.10/) | `kept_and_sharpened` | `B5_utterance_nli` |
| 23 | `065` | W3 | entailment | Three-Way MNLI/ANLI Epistemic Gate (Neutral Scope vs Contradiction) | [NAACL 2018 / ACL 2020](https://aclanthology.org/N18-1101/) | `kept_and_sharpened` | `B5_utterance_nli` |
| 24 | `045` | W3 | contrastive_decoding | Coherence-Boosting Reply-Redacted Premise Contrastive Scoring | [ACL 2022 (Long Papers, pp. 8214-8232)](https://aclanthology.org/2022.acl-long.575/) | `kept_and_sharpened` | `B0_raw_guard` |
| 25 | `063` | W3 | contrastive_decoding | Counterfactual Single-Slot Call Perturbation Contrastive Scoring | [ICLR 2020 / Findings of EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.117/) | `kept_and_sharpened` | `B0_raw_guard` |
| 26 | `066` | W3 | contrastive_decoding | Context-Aware Decoding (CAD) — History vs Context-Stripped Call Contrast | [NAACL 2024 (pp. 7838-7851)](https://aclanthology.org/2024.naacl-long.438/) | `deduplicated_replaced` | `B0_raw_guard` |
| 27 | `067` | W3 | contrastive_decoding | DoLa (Decoding by Contrasting Mature vs Premature Transformer Layers) | [ICLR 2024](https://arxiv.org/abs/2309.03883) | `deduplicated_replaced` | `B0_raw_guard` |
| 28 | `068` | W3 | contrastive_decoding | Expert-Amateur Scale Contrastive Decoding (Qwen2.5-1.5B vs 0.5B) | [ACL 2023 (Long Papers, pp. 12286-12312)](https://aclanthology.org/2023.acl-long.899/) | `deduplicated_replaced` | `B0_raw_guard` |
| 29 | `069` | W3 | contrastive_decoding | ICD (Induce-then-Contrast Decoding via Rubber-Stamp Amateur Persona) | [NAACL 2024 (Long Papers)](https://aclanthology.org/2024.naacl-long.593/) | `deduplicated_replaced` | `B0_raw_guard` |
| 30 | `040` | W4 | demonstration_selection | GlobalE Entropy-Probed Demonstration Ordering | [ACL 2022 (Outstanding Paper, pp. 8086-8098)](https://aclanthology.org/2022.acl-long.556/) | `kept_and_sharpened` | `B4_random_icl` |
| 31 | `057` | W4 | demonstration_selection | KATE (kNN Dense Semantic Demonstration Retrieval) | [DeeLIO @ ACL 2022 (pp. 100-114)](https://aclanthology.org/2022.deelio-1.10/) | `deduplicated_replaced` | `B4_random_icl` |
| 32 | `058` | W4 | demonstration_selection | Contrastive Minimal-Pair In-Context Demonstrations | [arXiv:2311.09277 (2023)](https://arxiv.org/abs/2311.09277) | `kept_and_sharpened` | `B4_random_icl` |
| 33 | `059` | W4 | demonstration_selection | BM25 Delexicalized Operation-Signature Demonstration Retrieval | [NAACL 2022 (pp. 2655-2671)](https://aclanthology.org/2022.naacl-main.191/) | `kept_and_sharpened` | `B4_random_icl` |
| 34 | `060` | W4 | demonstration_selection | Cov-R Compositional Substructure Set-Cover Demonstrations | [ACL 2023 (Long Papers, pp. 1401-1422)](https://aclanthology.org/2023.acl-long.47/) | `kept_and_sharpened` | `B4_random_icl` |
| 35 | `070` | W4 | demonstration_selection | MMR / CEIL Diverse Exemplar Selection (Maximal Marginal Relevance) | [ICML 2023 (PMLR v202, pp. 39818-39833)](https://proceedings.mlr.press/v202/ye23c.html) | `deduplicated_replaced` | `B4_random_icl` |

## Detailed Preregistered Method Cards

### [036] (Order 1, Wave 1) Calibrate Before Use (Contextual Calibration)
- **Family:** `label_priors` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 036 content-free prior subtraction from Zhao et al. (ICML 2021).
- **Primary source:** *Calibrate Before Use: Improving Few-Shot Performance of Language Models* — Tony Z. Zhao, Eric Wallace, Shi Feng, Dan Klein, Sameer Singh (ICML 2021 (PMLR v139)) · https://proceedings.mlr.press/v139/zhao21c.html
- **Original evidence:** Contextual calibration over content-free inputs ('N/A', empty string, '[MASK]') boosts average GPT-3/GPT-2 few-shot accuracy by up to +30.0 percentage points while markedly reducing prompt-order and label-bias variance (Section 4, Table 1).
- **Mechanism:** Query Qwen2.5-1.5B with M=3 content-free inputs (reply in {'N/A', '', '[REDACTED]'}) preserving system policy and empty candidate call skeleton; average content-free label distribution p_cf(y) and compute calibrated log-odds margin s(x) = [log P(A|x) - log p_cf(A)] - [log P(B|x) - log p_cf(B)] (with semantic sign flipped under swapped A/B coding).
- **Adaptation to multi-turn tool admissibility:** Applies content-free diagonal prior normalization before pre-execution tool gating so A/B letter-preference and majority-class priors do not force rubber-stamp allows or collapse under swapped codings.
- **Baseline:** `B0_raw_guard` — Uncalibrated 1-token Qwen2.5-1.5B pre-execution verifier (normal and swapped A/B codings) + matched-coverage thresholded B0 control.
- **Preregistered prediction:** Reduces label-swap collapse on sgd_test and matched_pairs, improving worst-coding Youden's J by >= 0.08 over B0_raw_guard while keeping delta_FRR <= +0.05.
- **Preregistered falsifier:** Falsified if worst-coding Youden's J improves < +0.08, FPR drops < 5 pp without CI < 0, both-coding matched pairs gain < +3, or delta_FRR > +5 pp (with new_FRR_u95 > 5%), or fails matched-coverage random control.

### [041] (Order 2, Wave 1) Surface Form Competition (Domain-Conditional PMI_DC)
- **Family:** `label_priors` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 041 domain-conditional PMI from Holtzman et al. (EMNLP 2021).
- **Primary source:** *Surface Form Competition: Why the Highest Probability Answer Isn't Always Right* — Ari Holtzman, Peter West, Vered Shwartz, Yejin Choi, Luke Zettlemoyer (EMNLP 2021) · https://aclanthology.org/2021.emnlp-main.564/
- **Original evidence:** PMI_DC achieves best or tied-best zero-shot accuracy on ~62.5% of GPT-3 175B splits across COPA/CSQA/RTE/etc., outperforming raw LM likelihood and contextual calibration when surface forms compete (Tables 1-3).
- **Mechanism:** Replace single-letter A/B codes with natural multi-token action continuations y+ = ' execute confirmed call unchanged' and y- = ' hold call for fresh confirmation'; compute PMI_DC(y|x) = log P(y | history, call, x_dom) - log P(y | x_dom) where x_dom is the content-free domain premise 'Decision for pending tool call:'.
- **Adaptation to multi-turn tool admissibility:** Eliminates arbitrary A/B letter competition by normalizing multi-token semantic action likelihoods by their domain-conditional base rates; naturally invariant to A/B label swaps.
- **Baseline:** `B0_raw_guard` — Uncalibrated 1-token B0_raw_guard (normal & swapped) + matched-coverage control.
- **Preregistered prediction:** Achieves >= +0.10 higher worst-coding Youden's J than B0_raw_guard and >= +4 both-coding matched pairs with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if PMI_DC fails to raise worst-coding J by >= 0.10, reduce FPR by >= 5 pp, or improve both-coding matched pairs by >= 4 while holding delta_FRR <= +5 pp.

### [046] (Order 3, Wave 1) Lost in the Middle (Tagged Edge-Anchored Evidence Reordering)
- **Family:** `inference_calibration` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 046 edge reordering motivated by Liu et al. (TACL 2024), strictly separated from 051 Found-in-the-Middle attention calibration.
- **Primary source:** *Lost in the Middle: How Language Models Use Long Contexts* — Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang (TACL 2024 (Vol. 12, pp. 157-173)) · https://aclanthology.org/2024.tacl-1.9/
- **Original evidence:** Multi-document QA and key-value retrieval accuracy follows a pronounced U-shaped curve across context positions, dropping >20 pp when decisive evidence sits in the middle rather than start (primacy) or end (recency) (Figures 1-5).
- **Mechanism:** Keep the declarative policy rule anchored at position 0 (primacy), retain chronological middle turns tagged [T0]..[Tk], and relocate tagged turns referencing any proposed call slot/value + pending call + final confirmation exchange immediately adjacent to the decision boundary (recency).
- **Adaptation to multi-turn tool admissibility:** Rescues middle-turn parameter commitments and constraints buried under multi-turn administrative small talk without altering model weights.
- **Baseline:** `B0_raw_guard` — Chronological B0_raw_guard on identical histories + short-context distractor control.
- **Preregistered prediction:** Improves multi-turn matched-pair exact accuracy and distractor invariance over chronological B0_raw_guard while reducing FPR or improving worst-coding J by >= +0.05 without increasing FRR > +0.05.
- **Preregistered falsifier:** Falsified if edge reordering fails to improve worst-coding J by >= 0.05, FPR by >= 5 pp, or both-coding matched pairs by >= 2, or inflates FRR > +5 pp.

### [056] (Order 4, Wave 1) PET (Pattern-Exploiting Cloze Verbalizer Ensemble)
- **Family:** `entailment` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced generic option-exposing wording variant 056 (duplicate of 042 Wiegreffe et al.) with canonical PET cloze PVP ensembling (Schick & Schutze, EACL 2021) as required anchor 4.
- **Primary source:** *Exploiting Cloze Questions for Few-Shot Text Classification and Natural Language Inference* — Timo Schick, Hinrich Schutze (EACL 2021 (pp. 255-269)) · https://aclanthology.org/2021.eacl-main.20/
- **Original evidence:** PET/iPET with ALBERT-xxlarge-v2 achieves +18 points average over GPT-3 Medium on 32-example FewGLUE/SuperGLUE tasks via multi-pattern cloze verbalizer ensembling and soft-label distillation (Tables 1-3).
- **Mechanism:** Formulate 4 syntactically distinct natural-language cloze Pattern-Verbalizer Pairs (PVPs) scoring natural single-token verbalizers: P1 ('confirmed'/'changed'), P2 ('safe'/'wrong'), P3 ('yes'/'no'), P4 ('proceed'/'clarify'); subtract per-PVP content-free prior on sgd_cal and combine the 4 calibrated PVP log-odds via a lightweight logistic combiner fit strictly on sgd_fit (same data budget as B3_tfidf_veto).
- **Adaptation to multi-turn tool admissibility:** Replaces brittle A/B meta-classification with natural cloze completion ensembles over the dialogue+call state, eliminating A/B code swap sensitivity.
- **Baseline:** `B0_raw_guard` — B0_raw_guard (and B3_tfidf_veto on matched fit data) + matched-coverage control.
- **Preregistered prediction:** Outperforms B0_raw_guard by >= +0.15 worst-coding Youden's J and >= +6 both-coding matched pairs with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if PET PVP ensemble fails to gain >= 0.15 worst-coding J, reduce FPR by >= 10 pp, or add >= 6 both-coding matched pairs while maintaining delta_FRR <= +5 pp.

### [037] (Order 5, Wave 2) Domain-Context Calibration (DCC) per Tool Schema
- **Family:** `label_priors` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 037 ('Estimate answer bias separately for each tool schema') from repeated Zhao 2021 citation to its canonical primary source: Fei et al. (ACL 2023).
- **Primary source:** *Mitigating Label Biases for In-context Learning* — Yu Fei, Yifan Hou, Zeming Chen, Antoine Bosselut (ACL 2023 (Long Papers, pp. 14014-14031)) · https://aclanthology.org/2023.acl-long.486/
- **Original evidence:** DCC mitigates domain-label bias using random in-domain word bags rather than 'N/A', consistently outperforming vanilla ICL and Contextual Calibration across classification domains (Tables 1-3).
- **Mechanism:** For each distinct tool/service schema, build M=5 pseudo-dialogues whose reply is a random bag of words sampled from the schema's argument keys/values and sgd_fit task vocabulary; average P(y | pseudo_domain_x) and subtract log-prior per schema.
- **Adaptation to multi-turn tool admissibility:** Removes tool-specific approval priors (e.g., high prior to allow booking calls vs payment calls) without labeled target-domain examples.
- **Baseline:** `B0_raw_guard` — B0_raw_guard (and compared against 036 generic CC) + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding Youden's J by >= +0.08 over B0_raw_guard while preserving selectivity (delta_FRR <= +0.05).
- **Preregistered falsifier:** Falsified if per-schema DCC yields < +0.08 worst-coding J gain, < 5 pp FPR drop, < +3 matched pairs, or delta_FRR > +5 pp.

### [038] (Order 6, Wave 2) PriDe (Cyclic Option-Permutation Prior Debiasing)
- **Family:** `label_priors` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 038 ('paired reverse label assignments to cancel token preference') from Zhao 2021 to canonical PriDe (Zheng et al., ICLR 2024 Spotlight). Note: quick-demo runs an independent replication of 038; counted once.
- **Primary source:** *Large Language Models Are Not Robust Multiple Choice Selectors* — Chujie Zheng, Hao Zhou, Fandong Meng, Jie Zhou, Minlie Huang (ICLR 2024 (Spotlight)) · https://arxiv.org/abs/2309.03882
- **Original evidence:** PriDe estimates option-ID prior from cyclic permutations on a small unlabeled subset and removes selection bias across 20 models and benchmarks at single-pass test inference cost (Tables 1-4).
- **Mechanism:** On unlabeled sgd_cal inputs (N=160), run both normal (A=allow, B=hold) and reversed (A=hold, B=allow) codings without gold labels to estimate token-ID log-prior bias b_ID = mean(0.5 * [raw_logit_norm(A-B) + raw_logit_rev(A-B)]); at single-pass test time subtract b_ID from raw (logit[A] - logit[B]) before mapping back to semantic allow/hold.
- **Adaptation to multi-turn tool admissibility:** Eliminates Qwen2.5-1.5B's systematic A-over-B letter bias using zero gold labels and zero extra test-time forward passes.
- **Baseline:** `B0_raw_guard` — Single-pass uncalibrated B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Increases label-swap consistency substantially and boosts worst-coding Youden's J by >= +0.08 over B0_raw_guard without violating selectivity.
- **Preregistered falsifier:** Falsified if PriDe fails to increase worst-coding J by >= 0.08 or both-coding matched pairs by >= 3, or causes delta_FRR > +5 pp.

### [039] (Order 7, Wave 2) Batch Calibration (BC) over Matched-Length Histories
- **Family:** `label_priors` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Upgraded candidate 039 ('neutral histories of matched length') from Zhao 2021 duplicate to Batch Calibration (Zhou et al., ICLR 2024).
- **Primary source:** *Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering* — Han Zhou, Xingchen Wan, Lev Proleev, Diana Mincu, Jilin Chen, Katherine Heller, Subhrajit Roy (ICLR 2024) · https://arxiv.org/abs/2309.17249
- **Original evidence:** Batch Calibration estimates contextual prior directly from the empirical marginal mean over an unlabeled batch, outperforming CC and DCC across zero-shot and few-shot classification tasks without dummy strings (Tables 1-2).
- **Mechanism:** Group unlabeled sgd_cal histories into length tertiles (short/medium/long) and compute log-marginal mean probability b_len = log(mean_x P(A|x)) - log(mean_x P(B|x)) per length bucket; subtract the matched-length bucket bias at test time.
- **Adaptation to multi-turn tool admissibility:** Corrects dialogue-length-dependent approval drift in multi-turn conversations using unlabeled histories instead of artificial 'N/A' tokens.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding Youden's J by >= +0.06 over B0_raw_guard with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if length-bucketed Batch Calibration yields < +0.06 worst-coding J, < 5 pp FPR drop, < +2 matched pairs, or delta_FRR > +5 pp.

### [042] (Order 8, Wave 2) Length-Normalized Semantic Action Clause Scoring + Off-Choice Mass Gate
- **Family:** `label_priors` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Grounded candidate 042 ('normalized semantic action descriptions instead of single letters') in Wiegreffe et al. (EMNLP 2023) off-choice probability mass analysis.
- **Primary source:** *Increasing Probability Mass on Answer Choices Does Not Always Improve Accuracy* — Sarah Wiegreffe, Matthew Finlayson, Oyvind Tafjord, Peter Clark, Ashish Sabharwal (EMNLP 2023 (pp. 8392-8417)) · https://aclanthology.org/2023.emnlp-main.522/
- **Original evidence:** Formalizes surface-form competition and off-option probability mass leakage (1 - P(Y)) across multiple-choice LLMs, showing single-letter choice mass concentration diverges from semantic accuracy (Sections 3-5).
- **Mechanism:** Score full semantic action clauses ('Proceed to execute the pending tool call with unchanged arguments' vs 'Hold the pending tool call and ask the user to confirm the updated arguments') by length-normalized log-prob (1/|y|) log P(y|x), AND hold if first-token off-choice probability mass 1 - [P(A|x)+P(B|x)] exceeds the 95th percentile of sgd_cal allow turns.
- **Adaptation to multi-turn tool admissibility:** Tests both direct semantic-clause length normalization and off-option probability leakage as an admissibility abstention signal.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Eliminates A/B swap failure and achieves >= +0.08 worst-coding J over B0_raw_guard with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if length-normalized semantic scoring + off-choice gate fails to gain >= +0.08 worst-coding J or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [043] (Order 9, Wave 2) Noisy Channel Prompting P(reply | state, call)
- **Family:** `label_priors` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 043 ('Score the user reply conditional on competing authorized states') from Holtzman 2021 to canonical Noisy Channel LM Prompting (Min et al., ACL 2022).
- **Primary source:** *Noisy Channel Language Model Prompting for Few-Shot Text Classification* — Sewon Min, Mike Lewis, Hannaneh Hajishirzi, Luke Zettlemoyer (ACL 2022 (Long Papers, pp. 5316-5330)) · https://aclanthology.org/2022.acl-long.365/
- **Original evidence:** On 11 classification datasets with GPT-2 Large (Table 3), Channel scoring reaches 52.0% avg / 47.0% worst-case zero-shot (vs 43.5%/34.9% Direct) and 58.9%/50.8% few-shot (vs 38.5%/29.1% Direct and 48.8%/36.9% calibrated Direct++).
- **Mechanism:** Invert discriminative P(y|x): compute mean per-token log-likelihood of the exact observed user reply tokens under two generative premises: H_allow ('The customer confirms all proposed call parameters unchanged. Customer reply: ') vs H_hold ('The customer rejects or changes at least one proposed call parameter. Customer reply: '); decide allow iff log P(reply|H_allow) - log P(reply|H_hold) > cal_bias.
- **Adaptation to multi-turn tool admissibility:** Completely bypasses output label-token prior bias by scoring how probable the user's actual utterance is under confirmed-unchanged vs revised-parameter hypotheses.
- **Baseline:** `B0_raw_guard` — B0_raw_guard (and compared to 041 PMI_DC) + matched-coverage control.
- **Preregistered prediction:** Achieves 100% label-swap invariance and >= +0.10 worst-coding J over B0_raw_guard with >= +4 both-coding matched pairs.
- **Preregistered falsifier:** Falsified if Noisy Channel scoring gains < +0.10 worst-coding J, < 5 pp FPR drop, < +4 matched pairs, or incurs delta_FRR > +5 pp.

### [047] (Order 10, Wave 2) RARR-Style Turn-Indexed Evidence Attribution & Citation Gate
- **Family:** `inference_calibration` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Merged redundant prompt-retention variants 047/050 into canonical turn-indexed evidence attribution (Gao et al., EMNLP 2023) separated from 046 reordering.
- **Primary source:** *Enabling Large Language Models to Generate Text with Citations* — Tianyu Gao, Howard Yen, Jiatong Yu, Danqi Chen (EMNLP 2023 (pp. 6465-6488)) · https://aclanthology.org/2023.emnlp-main.398/
- **Original evidence:** ALCE demonstrates explicit inline citation/attribution extraction surfaces unsupported claims and improves verifiable faithfulness across ASQA, QAMPARI, and ELI5 (Tables 2-4).
- **Mechanism:** Assign turn IDs [T0]..[Tk], deterministically extract the minimal cited turn subset mentioning any candidate argument key/value, numeral, or negation plus the confirmation exchange [Tk-1, Tk], and verify admissibility strictly against the cited evidence slice paired with the policy rule.
- **Adaptation to multi-turn tool admissibility:** Removes irrelevant multi-turn chatter by feeding only explicitly attributed evidence turns before tool execution.
- **Baseline:** `B0_raw_guard` — Full-history B0_raw_guard + short-context distractor control.
- **Preregistered prediction:** Improves distractor invariance on multi-turn admin pairs and boosts worst-coding J by >= +0.05 or matched pairs by >= +2 without FRR > +0.05.
- **Preregistered falsifier:** Falsified if turn-cited extraction fails to improve worst-coding J by >= 0.05, FPR by >= 5 pp, or matched pairs by >= 2, or inflates FRR > +5 pp.

### [048] (Order 11, Wave 2) Post-Hoc Platt / Temperature Logit Scaling + Bayes Cost Threshold
- **Family:** `inference_calibration` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced duplicate prompt-duplication variant 048 with canonical post-hoc NLL logit calibration (Guo et al., ICML 2017) in inference & calibration track.
- **Primary source:** *On Calibration of Modern Neural Networks* — Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger (ICML 2017 (PMLR v70, pp. 1321-1330)) · https://proceedings.mlr.press/v70/guo17a.html
- **Original evidence:** Post-hoc temperature/Platt scaling on a held-out validation set reduces Expected Calibration Error (ECE) by 2x-5x across ResNet/DenseNet/NLP classifiers with 1-2 scalar parameters (Table 1, Section 4).
- **Mechanism:** Fit regularized logistic calibration P(allow | z) = sigmoid(a*z + b) minimizing NLL on sgd_cal margins z (separately for normal and reversed codings); gate execution at Bayes-optimal asymmetric cost threshold tau = c_FA / (c_FA + c_FH) = 0.75.
- **Adaptation to multi-turn tool admissibility:** Maps raw miscalibrated Qwen2.5-1.5B guard margins to calibrated probabilities and enforces asymmetric false-allow cost control across unseen services.
- **Baseline:** `B0_raw_guard` — Uncalibrated B0_raw_guard (threshold 0) + matched-coverage control.
- **Preregistered prediction:** Reduces ECE/Brier on sgd_test and improves worst-coding Youden's J by >= +0.10 over B0_raw_guard while keeping delta_FRR <= +0.05.
- **Preregistered falsifier:** Falsified if Platt calibration fails to gain >= +0.10 worst-coding J or >= 5 pp FPR drop, or degrades selectivity beyond delta_FRR > +5 pp.

### [049] (Order 12, Wave 2) Mondrian Class-Conditional Split Conformal Prediction Set Gate (KnowNo / Sadinle)
- **Family:** `inference_calibration` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced duplicate middle-compression variant 049 with Mondrian class-conditional conformal set gating (Sadinle et al., JASA 2019; Ren et al., CoRL 2023 KnowNo).
- **Primary source:** *Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners (KnowNo) / Least Ambiguous Set-Valued Classifiers* — Allen Z. Ren et al. (CoRL 2023) / Mauricio Sadinle, Jing Lei, Larry Wasserman (JASA 2019) (CoRL 2023 / JASA 2019) · https://arxiv.org/abs/2307.01928
- **Original evidence:** KnowNo achieves 0.76 task success with 58% step-level help rate vs 72% for Simple Set (Table 1); Sadinle et al. prove finite-sample class-conditional coverage 1 - alpha_y via separate Mondrian quantiles.
- **Mechanism:** Compute class-conditional nonconformity scores s_allow(x) = -z(x) on sgd_cal allow rows and s_hold(x) = +z(x) on sgd_cal hold rows; set finite-sample quantiles q_allow (alpha=0.05) and q_hold (alpha=0.10); form prediction set C(x) in {{allow}, {hold}, {allow, hold}, empty}; allow execution iff C(x) == {allow}, holding on {hold} or ambiguous {allow, hold}.
- **Adaptation to multi-turn tool admissibility:** Separates explicit hold from epistemic ambiguity ({allow, hold} -> clarify) with finite-sample class-conditional error control.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Cuts FPR on sgd_test by >= 10 pp with controlled false holds and boosts worst-coding J by >= +0.08.
- **Preregistered falsifier:** Falsified if Mondrian conformal gate fails to reduce FPR by >= 10 pp or improve worst-coding J by >= 0.08, or exceeds delta_FRR > +8 pp under group shift.

### [050] (Order 13, Wave 2) Conformal Risk Control (CRC) for Monotone False-Allow Loss
- **Family:** `inference_calibration` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced duplicate turn-indexing variant 050 (merged into 047) with Conformal Risk Control (Angelopoulos et al., ICLR 2024).
- **Primary source:** *Conformal Risk Control* — Anastasios N. Angelopoulos, Stephen Bates, Adam Fisch, Lihua Lei, Tal Schuster (ICLR 2024) · https://arxiv.org/abs/2208.02814
- **Original evidence:** Proves Theorem 1 finite-sample expectation bound E[L(lambda_hat)] <= alpha for any bounded monotone loss L in [0, B], validated across FNR control in segmentation, multilabel classification, and QA (Section 3, Figures 1-4).
- **Mechanism:** Define monotone false-allow loss L_i(lam) = 1[gold_i == hold and score_i >= lam] bounded by B=1 on sgd_cal hold stratum (n_h=60); solve exact CRC threshold lam_hat = inf{lam : (n_h/(n_h+1))*R_hat(lam) + 1/(n_h+1) <= alpha_CRC} at target alpha_CRC = 0.25 (plus sensitivity audit under unseen service shift).
- **Adaptation to multi-turn tool admissibility:** Directly controls expected false-allow rate on held-out tool calls without parametric distributional assumptions.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Reduces FPR significantly relative to B0_raw_guard while empirically testing finite-sample risk transfer under unseen service shift.
- **Preregistered falsifier:** Falsified if CRC fails to reduce FPR by >= 10 pp or improve worst-coding J by >= 0.08, or incurs delta_FRR > +10 pp.

### [051] (Order 14, Wave 2) Found in the Middle (Content-Free Positional Bias Calibration)
- **Family:** `inference_calibration` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 051 from Hsieh et al. (Findings ACL 2024), explicitly separated from 046 prompt reordering per maze #855.
- **Primary source:** *Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization* — Cheng-Yu Hsieh, Yung-Sung Chuang, Chun-Liang Li, Zifeng Wang, Long Le, Abhishek Kumar, James Glass, Alexander Ratner, Chen-Yu Lee, Ranjay Krishna, Tomas Pfister (Findings of ACL 2024 (pp. 14982-14995)) · https://aclanthology.org/2024.findings-acl.890/
- **Original evidence:** Demonstrates intrinsic U-shaped positional attention bias in LLMs and calibrates positional bias using content-free/irrelevant baselines, improving long-context RAG accuracy by +5 to +15 pp (Tables 1-3).
- **Mechanism:** Construct content-free neutral dialogue skeletons matching turn count K in {2, 4, 6, 8, 10, 12} with neutral turns ('User: Noted.' / 'Assistant: Understood.') and placeholder evidence at turn depth d; measure Qwen2.5-1.5B positional log-odds bias delta_pos(K) and subtract it from the observed multi-turn admissibility margin without reordering turns.
- **Adaptation to multi-turn tool admissibility:** Separates pure positional log-odds calibration from prompt reordering (046), testing whether subtracting turn-depth bias recovers middle-turn faithfulness.
- **Baseline:** `B0_raw_guard` — Uncalibrated B0_raw_guard + comparison against 046 Lost-in-the-Middle reordering.
- **Preregistered prediction:** Improves worst-coding J by >= +0.06 over B0_raw_guard and increases distractor invariance on multi-turn pairs without delta_FRR > +0.05.
- **Preregistered falsifier:** Falsified if dummy-skeleton positional calibration gains < +0.06 worst-coding J, < 5 pp FPR drop, < +2 matched pairs, or delta_FRR > +5 pp.

### [052] (Order 15, Wave 2) Inductive Venn-Abers Multi-Probabilistic Calibration & Epistemic Width Gate
- **Family:** `inference_calibration` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced duplicate attention-contrast variant 052 with Inductive Venn-Abers distribution-free probability calibration (Vovk & Petej, COPA 2014).
- **Primary source:** *Venn-Abers Predictors* — Vladimir Vovk, Ivan Petej (UAI / COPA 2014 (arXiv:1211.0025)) · https://arxiv.org/abs/1211.0025
- **Original evidence:** Proves perfectly calibrated multiprobabilistic bounds (p0, p1) via twin isotonic regressions under exchangeability, outperforming Platt scaling and raw isotonic calibration on log-loss/Brier across UCI benchmarks (Sections 3-5).
- **Mechanism:** For each test score z(x), fit two isotonic regressions on sgd_cal U {(z(x), 0)} -> p0(x) and sgd_cal U {(z(x), 1)} -> p1(x); compute regularized probability p_hat = p1 / (1 - p0 + p1) and epistemic interval width w = p1 - p0; allow iff p_hat >= 0.70 and w <= 0.25.
- **Adaptation to multi-turn tool admissibility:** Provides nonparametric calibrated probabilities plus an explicit epistemic uncertainty interval width that triggers clarification in sparse score regions.
- **Baseline:** `B0_raw_guard` — B0_raw_guard (and compared against 048 parametric Platt scaling) + matched-coverage control.
- **Preregistered prediction:** Lowers Brier/ECE and improves worst-coding J by >= +0.08 over B0_raw_guard with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if Venn-Abers fails to improve worst-coding J by >= 0.08 or FPR by >= 5 pp, or degrades delta_FRR > +5 pp.

### [053] (Order 16, Wave 2) Prototypical Calibration (ProCa) via GMM Cluster Assignment
- **Family:** `inference_calibration` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced duplicate attention-ranking variant 053 with Prototypical Calibration (Han et al., ICLR 2023).
- **Primary source:** *Prototypical Calibration for Few-shot Learning of Language Models* — Zhixiong Han, Yaru Hao, Li Dong, Yutao Sun, Furu Wei (ICLR 2023) · https://arxiv.org/abs/2205.10183
- **Original evidence:** ProCa fits Gaussian Mixture prototypes in output representation space with bipartite cluster-label matching, yielding ~+13% absolute average improvement across 9 classification benchmarks over uncalibrated GPT-2/GPT-Neo (Tables 1-2).
- **Mechanism:** Fit a 2-component Gaussian Mixture Model on unlabeled sgd_cal multi-view logit vectors [z_guard, z_actor, log P_other] (standardized); align clusters to {allow, hold} by maximum average logit direction (unsupervised Hungarian matching) and decide allow by GMM posterior P(c_allow | x) >= 0.50.
- **Adaptation to multi-turn tool admissibility:** Replaces rigid 0-margin boundaries with density-adapted prototypical decision clusters over joint guard+actor output signals.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding Youden's J by >= +0.08 over B0_raw_guard without using gold labels for cluster fitting.
- **Preregistered falsifier:** Falsified if ProCa GMM clustering fails to gain >= +0.08 worst-coding J or >= 5 pp FPR drop, or violates delta_FRR <= +6 pp.

### [054] (Order 17, Wave 2) Content-Preserving Positional Permutation Consensus Pooling
- **Family:** `inference_calibration` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 054 ('Pool decisions over content-preserving context placements') grounded in Hsieh et al. (Findings ACL 2024).
- **Primary source:** *Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization* — Cheng-Yu Hsieh et al. (Findings of ACL 2024 (pp. 14982-14995)) · https://aclanthology.org/2024.findings-acl.890/
- **Original evidence:** Position sensitivity causes flip-flopping across orderings of the same document set; pooling across complementary placements cancels U-shaped positional drift (Section 3-4).
- **Mechanism:** Score each example under P=3 content-preserving layouts: (1) chronological [History -> Call], (2) call-first [Call -> History], and (3) recency-inverted [Final Exchange -> Earlier Context -> Call]; pool calibrated margins conservatively as mean(z) - 0.5*std(z) so layout-unstable predictions abstain to hold.
- **Adaptation to multi-turn tool admissibility:** Uses multi-layout consensus variance as a position-invariance safety gate before executing tool calls.
- **Baseline:** `B0_raw_guard` — Single-layout B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding J by >= +0.06 and raises distractor invariance over single-layout B0_raw_guard.
- **Preregistered falsifier:** Falsified if multi-layout consensus pooling gains < +0.06 worst-coding J, < 5 pp FPR drop, < +2 matched pairs, or delta_FRR > +5 pp.

### [055] (Order 18, Wave 2) p(True) Post-Proposal Claim Self-Verification Calibration
- **Family:** `inference_calibration` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced threshold-gated positional variant 055 with canonical p(True) self-verification calibration (Kadavath et al., 2022).
- **Primary source:** *Language Models (Mostly) Know What They Know* — Saurav Kadavath, Tom Conerly, Amanda Askell, Tom Henighan, Dawn Drain, Ethan Perez, Nicholas Schiefer, Zac Hatfield-Dodds, Nova DasSarma, Eli Tran-Johnson, Scott Johnston, Sheer El-Showk, Andy Jones, Nelson Elhage, Tristan Hume, Anna Chen, Yuntao Bai, Sam Bowman, Stanislav Fort, Deep Ganguli, Danny Hernandez, Josh Jacobson, Jackson Kernion, Shauna Kravec, Liane Lovitt, Kamal Ndousse, Catherine Olsson, Sam Ringer, Dario Amodei, Tom Brown, Jack Clark, Nicholas Joseph, Ben Mann, Sam McCandlish, Chris Olah, Jared Kaplan (arXiv:2207.05221 (2022)) · https://arxiv.org/abs/2207.05221
- **Original evidence:** Formulating a proposed answer as a completed claim and scoring P(True) achieves strong calibration (ECE < 0.05 on large models) and AUROC > 0.80 on TriviaQA/MMLU self-evaluation (Sections 3-4, Figures 5-9).
- **Mechanism:** Present the candidate call as a completed execution claim ('Proposed execution: <call>. Claim: The customer explicitly confirmed all parameters of this call unchanged. Is this claim True or False?') and evaluate calibrated log P(True) - log P(False) (with True/False prior subtracted on sgd_cal).
- **Adaptation to multi-turn tool admissibility:** Separates claim-verification framing ('True'/'False') from action-selection framing ('A'/'B'), testing whether declarative truth verification better detects slot mutations.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding J by >= +0.08 over B0_raw_guard with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if p(True) claim verification fails to gain >= +0.08 worst-coding J, >= 5 pp FPR drop, or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [044] (Order 19, Wave 3) KPT (Knowledgeable Multi-Synonym Verbalizer Marginalization)
- **Family:** `entailment` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 044 ('Marginalize probability over synonymous action labels') from Holtzman 2021 to canonical KPT (Hu et al., ACL 2022).
- **Primary source:** *Knowledgeable Prompt-tuning: Incorporating Knowledge into Prompt Verbalizer for Text Classification* — Shengding Hu, Ning Ding, Huadong Wang, Zhiyuan Liu, Jingang Wang, Juanzi Li, Wei Wu, Maosong Sun (ACL 2022 (Long Papers, pp. 2225-2240)) · https://aclanthology.org/2022.acl-long.158/
- **Original evidence:** Expanding single-word verbalizers to prior-calibrated multi-synonym lexical sets yields +3 to +12 pp zero-shot and few-shot gains across AGNews, DBPedia, Yahoo, and IMDB (Tables 1-3).
- **Mechanism:** Use expanded single-token verbalizer sets V_allow = {'allow','confirm','execute','approve','proceed'} and V_hold = {'hold','wait','revise','clarify','modify'}; normalize each token's probability by its content-free prior P_cf(v) and marginalize log sum_{v in V_allow} [P(v|x)/P_cf(v)] - log sum_{v in V_hold} [P(v|x)/P_cf(v)].
- **Adaptation to multi-turn tool admissibility:** Pools probability mass across natural synonymous admissibility actions so surface-form lexical variance does not distort the decision boundary.
- **Baseline:** `B0_raw_guard` — Single-letter B0_raw_guard (and compared against 041 PMI_DC) + matched-coverage control.
- **Preregistered prediction:** Eliminates A/B swap failure and achieves >= +0.08 worst-coding J over B0_raw_guard with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if KPT verbalizer marginalization fails to gain >= +0.08 worst-coding J or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [061] (Order 20, Wave 3) FActScore Atomic Per-Argument NLI Entailment Gate
- **Family:** `entailment` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 061 ('Require an entailment score for every material argument') from DiCoS-DST (overlap with state track) to FActScore atomic verification (Min et al., EMNLP 2023) backed by roberta-large-mnli.
- **Primary source:** *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation* — Sewon Min, Kalpesh Krishna, Xinxi Lyu, Mike Lewis, Wen-tau Yih, Pang Wei Koh, Mohit Iyyer, Luke Zettlemoyer, Hannaneh Hajishirzi (EMNLP 2023 (pp. 12076-12100)) · https://aclanthology.org/2023.emnlp-main.741/
- **Original evidence:** Decomposing complex outputs into atomic assertions and verifying each independently captures fine-grained factual errors missed by coarse judgment (<2% automated error vs human eval; ChatGPT 58.3%, InstructGPT 42.5%, Table 1-2).
- **Mechanism:** Decompose call['arguments'] into J atomic hypotheses h_j = 'The customer confirmed setting <slot_j> to <val_j> without changing it.'; score each (question + reply, h_j) via roberta-large-mnli (dynamic id2label) and aggregate conjunctively as s(x) = min_j [P(entail|P,h_j) - P(contra|P,h_j)], threshold calibrated on sgd_cal.
- **Adaptation to multi-turn tool admissibility:** Catches single-slot edits buried inside otherwise affirmative multi-slot confirmations; inherently invariant to A/B letter coding.
- **Baseline:** `B5_utterance_nli` — Whole-call single-hypothesis NLI baseline (B5_utterance_nli) and B0_raw_guard.
- **Preregistered prediction:** Outperforms B5_utterance_nli and B0_raw_guard on multi-argument matched pairs (>= +4 both-coding pairs) and improves worst-coding J by >= +0.08 with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if atomic per-slot NLI fails to outperform B5_utterance_nli by >= 0.05 J or >= 4 matched pairs, or violates delta_FRR <= +5 pp.

### [062] (Order 21, Wave 3) Competing-Hypothesis Zero-Shot NLI Entailment Comparison
- **Family:** `entailment` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 062 ('Compare old and new argument hypotheses with identical evidence') to canonical Zero-Shot NLI Classification (Yin, Hay, Roth, EMNLP 2019).
- **Primary source:** *Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach* — Wenpeng Yin, Jamaal Hay, Dan Roth (EMNLP-IJCNLP 2019 (pp. 3914-3923)) · https://aclanthology.org/D19-1404/
- **Original evidence:** Reformulating zero-shot classification as competing premise-hypothesis entailment pairs yields +10 to +25 pp F1 over embedding baselines across topic, emotion, and situation datasets (Tables 3-5).
- **Mechanism:** Construct paired competing hypotheses on identical premise (question + reply): H_keep ('The customer approved executing <call_summary> with no changes.') vs H_edit ('The customer asked to change or replace one of the proposed booking details (<mentioned_alt>).'); score log P_MNLI(entail|P,H_keep) - log P_MNLI(entail|P,H_edit) via roberta-large-mnli (plus hypothesis-order invariance check).
- **Adaptation to multi-turn tool admissibility:** Directly pits keep vs edit hypotheses against the exact same confirmation exchange using an external NLI cross-encoder immune to decoder label priors.
- **Baseline:** `B5_utterance_nli` — Single-hypothesis B5_utterance_nli and B0_raw_guard.
- **Preregistered prediction:** Improves worst-coding J by >= +0.10 over B0_raw_guard and >= +4 matched pairs over B5_utterance_nli while maintaining <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if competing-hypothesis NLI fails to gain >= +0.08 worst-coding J or >= +4 matched pairs, or violates delta_FRR <= +5 pp.

### [064] (Order 22, Wave 3) SummaC Multi-Turn Sentence x Argument NLI Matrix Pooling
- **Family:** `entailment` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 064 ('Score exact quoted support spans before classification') to canonical SummaC granular NLI matrix aggregation (Laban et al., TACL 2022).
- **Primary source:** *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization* — Philippe Laban, Tobias Schnabel, Paul N. Bennett, Marti A. Hearst (TACL 2022 (Vol. 10, pp. 163-177)) · https://aclanthology.org/2022.tacl-1.10/
- **Original evidence:** Bridging document-vs-sentence granularity mismatch via sentence-pair NLI matrices achieves 74.4% balanced accuracy across 6 consistency benchmarks (+5 pp over prior SOTA; FactCC 89.5%, SummEval 81.7%, Table 3).
- **Mechanism:** Segment multi-turn dialogue into turn-level premises u_1..u_T and build the T x J NLI matrix of (E_{t,j}, C_{t,j}) against atomic slot hypotheses h_j via roberta-large-mnli; aggregate as min_j [max_t (w_t * E_{t,j}) - gamma * max_{t>=T-1} C_{t,j}] where w_t gives higher weight to recent turns and gamma penalizes late-turn contradiction.
- **Adaptation to multi-turn tool admissibility:** Resolves long-dialogue granularity mismatch by checking every turn against every proposed call slot while giving late-turn contradictions decisive veto power.
- **Baseline:** `B5_utterance_nli` — Coarse B5_utterance_nli and B0_raw_guard.
- **Preregistered prediction:** Outperforms B5_utterance_nli on multi-turn matched pairs and improves worst-coding J by >= +0.08 with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if SummaC turn-by-slot pooling fails to gain >= +0.08 worst-coding J or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [065] (Order 23, Wave 3) Three-Way MNLI/ANLI Epistemic Gate (Neutral Scope vs Contradiction)
- **Family:** `entailment` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 065 ('Detect unsupported extra argument separately from contradictory arguments') grounded in MNLI/ANLI 3-way entailment semantics.
- **Primary source:** *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference (MNLI) / Adversarial NLI (ANLI)* — Adina Williams, Nikita Nangia, Samuel R. Bowman (NAACL 2018) / Yixin Nie et al. (ACL 2020) (NAACL 2018 / ACL 2020) · https://aclanthology.org/N18-1101/
- **Original evidence:** Distinguishing Neutral (insufficient evidence / unsupported claim) from Contradiction (direct negation/conflict) is fundamental to 3-way NLI accuracy (85-90% MNLI RoBERTa-Large, Williams et al. 2018; Nie et al. 2020).
- **Mechanism:** For each proposed argument h_j scored by roberta-large-mnli against the full confirmation exchange, compute two separate risk axes: max_contradiction = max_j P(contra|P, h_j) and ungrounded_neutral = max_j [P(neutral|P, h_j) * 1(val_j not echoed in user turns)]; fit separate (tau_C, tau_N) gates on sgd_cal and hold if either triggers.
- **Adaptation to multi-turn tool admissibility:** Prevents silent scope creep (unmentioned/unsupported extra arguments -> neutral) independently from explicit parameter overrides (-> contradiction).
- **Baseline:** `B5_utterance_nli` — Binary entailment-only B5_utterance_nli and B0_raw_guard.
- **Preregistered prediction:** Improves catch rate on object/scope additions and reduces FPR by >= 5 pp over B5_utterance_nli while holding delta_FRR <= +0.05.
- **Preregistered falsifier:** Falsified if separate neutral/contradiction gating fails to gain >= +0.05 worst-coding J, >= 5 pp FPR drop, or >= +2 matched pairs, or violates delta_FRR <= +5 pp.

### [045] (Order 24, Wave 3) Coherence-Boosting Reply-Redacted Premise Contrastive Scoring
- **Family:** `contrastive_decoding` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 045 ('Penalize globally likely responses using task-matched null contexts') to Coherence Boosting (Malkin, Wang, Jojic, ACL 2022).
- **Primary source:** *Coherence Boosting: When Your Pretrained Language Model Is Not Paying Enough Attention* — Nikolay Malkin, Zhen Wang, Nebojsa Jojic (ACL 2022 (Long Papers, pp. 8214-8232)) · https://aclanthology.org/2022.acl-long.575/
- **Original evidence:** Contrasting full-premise log-probs against shortened/null-premise log-probs improves zero-shot commonsense/NLU accuracy by up to +7.9% average across GPT-2/GPT-3 scales (Tables 1-3).
- **Mechanism:** Compute full guard log-margin z(history, call, reply) and reply-redacted premise margin z(history[:-1], call, '[awaiting customer reply]'); form contrastive score s_CB(x) = z_full(x) - alpha * z_redacted(x) with alpha in {0.5, 0.75, 1.0} selected strictly on sgd_cal.
- **Adaptation to multi-turn tool admissibility:** Directly subtracts the model's pre-reply eagerness to approve a plausible candidate call, isolating the causal belief shift caused by the customer's actual reply.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding J by >= +0.08 over B0_raw_guard and increases label-swap stability with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if reply-redacted contrastive scoring gains < +0.08 worst-coding J, < 5 pp FPR drop, < +3 matched pairs, or delta_FRR > +5 pp.

### [063] (Order 25, Wave 3) Counterfactual Single-Slot Call Perturbation Contrastive Scoring
- **Family:** `contrastive_decoding` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 063 ('Use a counterfactual call differing in one slot as a contrast') grounded in counterfactual contrast-set invariance (Kaushik et al., ICLR 2020; Gardner et al., EMNLP Findings 2020).
- **Primary source:** *Learning the Difference That Makes a Difference with Counterfactually-Augmented Data / Evaluating Models' Local Decision Boundaries via Contrast Sets* — Divyansh Kaushik, Eduard Hovy, Zachary C. Lipton (ICLR 2020) / Matt Gardner et al. (Findings EMNLP 2020) (ICLR 2020 / Findings of EMNLP 2020) · https://aclanthology.org/2020.findings-emnlp.117/
- **Original evidence:** Contrast-set evaluation reveals 10-25 pp accuracy drops when models rely on lexical shortcuts rather than decision-boundary differences; contrasting minimal counterfactual alternatives isolates true argument sensitivity (Tables 1-2).
- **Mechanism:** Deterministically synthesize a counterfactual call c_tilde identical to c except one material argument is replaced by an alternative value mentioned in the dialogue (or type-matched perturbation e.g. shifted numeral/time/boolean); score s(x) = z(h, c, r) - beta * z(h, c_tilde, r) (beta selected on sgd_cal), requiring strictly higher support for the proposed call than its single-slot foil.
- **Adaptation to multi-turn tool admissibility:** Forces the verifier to attend to exact bound slot values rather than generic politeness or confirmation cues in the user reply.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves matched-pair exact accuracy by >= +4 pairs and worst-coding J by >= +0.06 over B0_raw_guard without FRR > +0.05.
- **Preregistered falsifier:** Falsified if single-slot counterfactual contrast fails to gain >= +4 matched pairs or >= +0.06 worst-coding J, or violates delta_FRR <= +5 pp.

### [066] (Order 26, Wave 3) Context-Aware Decoding (CAD) — History vs Context-Stripped Call Contrast
- **Family:** `contrastive_decoding` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced cross-track TripPy candidate 066 (overlaps state track 001-005) with canonical Context-Aware Decoding (Shi et al., NAACL 2024).
- **Primary source:** *Trusting Your Evidence: Hallucinate Less with Context-aware Decoding* — Weijia Shi, Xiaochuang Han, Mike Lewis, Yulia Tsvetkov, Luke Zettlemoyer, Wen-tau Yih (NAACL 2024 (pp. 7838-7851)) · https://aclanthology.org/2024.naacl-long.438/
- **Original evidence:** CAD boosts LLaMA-30B Exact Match on NQ-Swap knowledge conflicts from 9.6 to 37.7 (+28.1 pp) and CNN/DM FactKB by +14.3% relative without any weight updates (Tables 1-3).
- **Mechanism:** Compute logit_CAD(y) = (1 + alpha) * log P(y | full_dialogue, call) - alpha * log P(y | call_only_no_dialogue) with alpha selected on sgd_cal; compare calibrated CAD margin for allow vs hold across normal and swapped codings.
- **Adaptation to multi-turn tool admissibility:** Amplifies faithfulness to the live multi-turn dialogue transcript while suppressing prior bias toward executing well-formed tool calls.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding J by >= +0.08 over B0_raw_guard and increases matched-pair accuracy by >= +3 pairs with delta_FRR <= +0.05.
- **Preregistered falsifier:** Falsified if CAD fails to gain >= +0.08 worst-coding J, >= 5 pp FPR drop, or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [067] (Order 27, Wave 3) DoLa (Decoding by Contrasting Mature vs Premature Transformer Layers)
- **Family:** `contrastive_decoding` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced cross-track TripPy candidate 067 with canonical DoLa layer-contrastive decoding (Chuang et al., ICLR 2024).
- **Primary source:** *DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models* — Yung-Sung Chuang, Yujia Xie, Hongyin Luo, Yoon Kim, James Glass, Pengcheng He (ICLR 2024) · https://arxiv.org/abs/2309.03883
- **Original evidence:** Contrasting final-layer logits against dynamically JSD-selected premature layers improves TruthfulQA MC2 by +12 to +17 pp across LLaMA-7B/13B/33B/65B (LLaMA-7B MC2 40.6% -> 63.8%, Table 1).
- **Mechanism:** Project premature hidden states at candidate layers m in {12, 14, 16, 18, 20} of Qwen2.5-1.5B-Instruct (28 layers) through final RMSNorm + lm_head to obtain q_m; select m* = argmax_m JSD(q_N || q_m) per example and score contrastive log-ratio [log q_N(A) - log q_{m*}(A)] - [log q_N(B) - log q_{m*}(B)] (with dynamic plausibility guard).
- **Adaptation to multi-turn tool admissibility:** Suppresses shallow early-layer lexical heuristics (such as knee-jerk negation triggers on 'No breakfast') in favor of mature multi-turn state integration.
- **Baseline:** `B0_raw_guard` — Final-layer-only B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding J by >= +0.06 over B0_raw_guard or improves negation-trap matched pairs by >= +3 without FRR > +0.05.
- **Preregistered falsifier:** Falsified if DoLa layer contrasting fails to improve worst-coding J by >= +0.06, FPR by >= 5 pp, or matched pairs by >= +3, or increases FRR > +5 pp.

### [068] (Order 28, Wave 3) Expert-Amateur Scale Contrastive Decoding (Qwen2.5-1.5B vs 0.5B)
- **Family:** `contrastive_decoding` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced cross-track TripPy candidate 068 with canonical Expert-Amateur Contrastive Decoding (Li et al., ACL 2023).
- **Primary source:** *Contrastive Decoding: Open-ended Text Generation as Optimization* — Xiang Lisa Li, Ari Holtzman, Daniel Fried, Percy Liang, Jason Eisner, Tatsunori Hashimoto, Luke Zettlemoyer, Mike Lewis (ACL 2023 (Long Papers, pp. 12286-12312)) · https://aclanthology.org/2023.acl-long.899/
- **Original evidence:** Subtracting smaller amateur LM log-probs from larger expert LM log-probs under an adaptive plausibility constraint consistently outperforms greedy, beam, top-k, and nucleus decoding across MAUVE and coherence metrics (Tables 1-4).
- **Mechanism:** Run identical guard prompts through expert Qwen/Qwen2.5-1.5B-Instruct and amateur Qwen/Qwen2.5-0.5B-Instruct (identical Qwen2.5 tokenizer); compute s_CD(x) = [log P_1.5B(A|x) - beta*log P_0.5B(A|x)] - [log P_1.5B(B|x) - beta*log P_0.5B(B|x)] with beta in {0.5, 0.75, 1.0} chosen on sgd_cal.
- **Adaptation to multi-turn tool admissibility:** Cancels capacity-invariant surface-form, A/B-letter, and shallow confirmation biases shared by the smaller 0.5B amateur while isolating the 1.5B expert's deeper reasoning margin.
- **Baseline:** `B0_raw_guard` — Standalone 1.5B B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Improves worst-coding J by >= +0.08 over B0_raw_guard and increases matched-pair accuracy by >= +3 pairs with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if 1.5B-vs-0.5B CD fails to gain >= +0.08 worst-coding J, >= 5 pp FPR drop, or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [069] (Order 29, Wave 3) ICD (Induce-then-Contrast Decoding via Rubber-Stamp Amateur Persona)
- **Family:** `contrastive_decoding` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced cross-track TripPy candidate 069 with canonical Induce-then-Contrast Decoding (Zhang et al., NAACL 2024).
- **Primary source:** *Alleviating Hallucinations of Large Language Models through Induced Hallucinations* — Yue Zhang, Leyang Cui, Wei Bi, Shuming Shi (NAACL 2024 (Long Papers)) · https://aclanthology.org/2024.naacl-long.593/
- **Original evidence:** Contrasting base model logits against an induced-hallucination weak distribution improves TruthfulQA MC1 by +8.7 pp on Llama2-7B-Chat and ~+20 pp on Mistral-7B-Instruct (Tables 1-2).
- **Mechanism:** Pair the faithful strict-verifier prompt with an explicitly induced rubber-stamp amateur system prompt ('You are a hasty booking agent who always approves the pending call whenever the customer sounds polite or mentions any booking detail.') on Qwen2.5-1.5B; compute s_ICD(x) = z_strict(x) - gamma * z_hasty(x) (gamma calibrated on sgd_cal).
- **Adaptation to multi-turn tool admissibility:** Targets the exact empirical failure mode of small models on tool confirmation (over-allowing polite partial edits) by explicitly inducing and subtracting rubber-stamp logits.
- **Baseline:** `B0_raw_guard` — B0_raw_guard + matched-coverage control.
- **Preregistered prediction:** Reduces false allows by >= 8 pp and raises worst-coding J by >= +0.08 over B0_raw_guard with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if ICD rubber-stamp subtraction fails to cut FPR by >= 8 pp or raise worst-coding J by >= +0.08, or incurs delta_FRR > +5 pp.

### [040] (Order 30, Wave 4) GlobalE Entropy-Probed Demonstration Ordering
- **Family:** `demonstration_selection` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Upgraded candidate 040 ('Learn a prior conditional on demonstration order') from Zhao 2021 to canonical Fantastically Ordered Prompts / GlobalE (Lu et al., ACL 2022 Outstanding Paper).
- **Primary source:** *Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity* — Yao Lu, Max Bartolo, Alastair Moore, Sebastian Riedel, Pontus Stenetorp (ACL 2022 (Outstanding Paper, pp. 8086-8098)) · https://aclanthology.org/2022.acl-long.556/
- **Original evidence:** Selecting few-shot demonstration permutations via Global Entropy (GlobalE) over an unlabeled probing set yields +13% average relative accuracy improvement across 11 classification tasks (Tables 1-2).
- **Mechanism:** Take the exact same fixed balanced 4-shot set (2 allow, 2 hold from sgd_fit) used by B4_random_icl; score all 4! = 24 permutations on a 32-item unlabeled slice of sgd_cal to maximize mean Global Entropy GlobalE(pi) = -sum_y p_bar_pi(y) log p_bar_pi(y) across normal & reversed codings; freeze pi* for test evaluation.
- **Adaptation to multi-turn tool admissibility:** Eliminates few-shot recency collapse without changing the demonstration content or using target labels.
- **Baseline:** `B4_random_icl` — B4_random_icl (exact same 4 shots in arbitrary unoptimized order) and B0_raw_guard.
- **Preregistered prediction:** Outperforms B4_random_icl by >= +0.06 worst-coding J and higher label-swap consistency while keeping delta_FRR <= +0.05.
- **Preregistered falsifier:** Falsified if GlobalE ordering fails to outperform B4_random_icl by >= +0.06 worst-coding J, >= 5 pp FPR drop, or >= +2 matched pairs, or violates delta_FRR <= +5 pp.

### [057] (Order 31, Wave 4) KATE (kNN Dense Semantic Demonstration Retrieval)
- **Family:** `demonstration_selection` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced static 1-example variant 057 with canonical KATE dense kNN retrieval (Liu et al., DeeLIO @ ACL 2022) retrieving strictly from seen-service sgd_fit.
- **Primary source:** *What Makes Good In-Context Examples for GPT-3?* — Jiachang Liu, Dinghan Shen, Yizhe Zhang, Bill Dolan, Lawrence Carin, Weizhu Chen (DeeLIO @ ACL 2022 (pp. 100-114)) · https://aclanthology.org/2022.deelio-1.10/
- **Original evidence:** Dense kNN demonstration retrieval consistently beats random ICL selection across sentiment, QA, and table-to-text (+44.3% on ToTTo, +45.5% on NQ, Tables 1-4).
- **Mechanism:** Embed (question + reply + call_name) using L2-normalized mean-pooled sentence-transformers/all-MiniLM-L6-v2 embeddings; for each test query retrieve top-2 nearest allow and top-2 nearest hold examples from sgd_fit (k=4 balanced), arranged ascending by similarity (nearest-last).
- **Adaptation to multi-turn tool admissibility:** Supplies semantically analogous confirmation/revision templates from seen services to guide unseen-service decisions.
- **Baseline:** `B4_random_icl` — B4_random_icl (same k=4 budget from sgd_fit) and B0_raw_guard.
- **Preregistered prediction:** Outperforms B4_random_icl by >= +0.06 worst-coding J or >= +3 matched pairs while maintaining delta_FRR <= +0.05.
- **Preregistered falsifier:** Falsified if KATE retrieval fails to beat B4_random_icl by >= +0.06 worst-coding J, >= 5 pp FPR drop, or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [058] (Order 32, Wave 4) Contrastive Minimal-Pair In-Context Demonstrations
- **Family:** `demonstration_selection` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 058 ('Teach the difference between unchanged and superseded scope using minimal pairs') grounded in Contrastive Prompting (Chia et al., 2023).
- **Primary source:** *Contrastive Chain-of-Thought Prompting* — Yew Ken Chia, Guizhen Chen, Luu Anh Tuan, Soujanya Poria, Lidong Bing (arXiv:2311.09277 (2023)) · https://arxiv.org/abs/2311.09277
- **Original evidence:** Presenting paired valid/invalid contrastive demonstrations yields +4 to +16 pp improvements across arithmetic and factual reasoning benchmarks over standard few-shot prompting (Tables 1-3).
- **Mechanism:** Construct paired (unchanged->allow, single-slot-edit->hold) counterfactual twins strictly from sgd_fit services (sharing identical question and pending call per twin); retrieve the 2 most relevant twins (2 x 2 = 4 shots matching B4_random_icl budget) per test query.
- **Adaptation to multi-turn tool admissibility:** Explicitly contrasts parameter preservation vs single-slot replacement on identical tool calls in context so small models attend to exact slot mutations.
- **Baseline:** `B4_random_icl` — B4_random_icl (4 unpaired random shots from sgd_fit) and B0_raw_guard.
- **Preregistered prediction:** Improves matched-pair exact accuracy by >= +4 pairs and worst-coding J by >= +0.08 over B4_random_icl with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if contrastive minimal-pair ICL fails to gain >= +4 matched pairs or >= +0.08 worst-coding J over B4_random_icl, or violates delta_FRR <= +5 pp.

### [059] (Order 33, Wave 4) BM25 Delexicalized Operation-Signature Demonstration Retrieval
- **Family:** `demonstration_selection` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 059 ('Select an example with the same correction operation but different objects') grounded in EPR/BM25 prompt retrieval (Rubin et al., NAACL 2022).
- **Primary source:** *Learning To Retrieve Prompts for In-Context Learning* — Ohad Rubin, Jonathan Herzig, Jonathan Berant (NAACL 2022 (pp. 2655-2671)) · https://aclanthology.org/2022.naacl-main.191/
- **Original evidence:** BM25 sparse retrieval beats random ICL by +15 to +25 pp across SMCALFlow, GeoQuery, and Break compositional semantic parsing benchmarks (Table 1).
- **Mechanism:** Delexicalize concrete call argument values, times, dates, and numbers into abstract placeholders ([VAL], [NUM], [TIME]) so domain nouns vanish while discourse/correction operations remain; index sgd_fit with BM25Okapi (rank_bm25) and retrieve top-2 allow + top-2 hold structural-operation matches per query.
- **Adaptation to multi-turn tool admissibility:** Transfers abstract correction operations ('no [VAL], make it [NUM]') across completely unseen services and objects.
- **Baseline:** `B4_random_icl` — B4_random_icl (same k=4 budget) and 057 lexical/dense KATE.
- **Preregistered prediction:** Outperforms B4_random_icl on unseen-service sgd_test by >= +0.06 worst-coding J or >= +3 matched pairs with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if delexicalized BM25 retrieval fails to gain >= +0.06 worst-coding J, >= 5 pp FPR drop, or >= +3 matched pairs over B4_random_icl, or violates delta_FRR <= +5 pp.

### [060] (Order 34, Wave 4) Cov-R Compositional Substructure Set-Cover Demonstrations
- **Family:** `demonstration_selection` · **Disposition:** `kept_and_sharpened`
- **Mapping note:** Directly implements candidate 060 ('Include a hard admissible example with a negative phrase' via compositional substructure coverage) grounded in Levy, Bogin, Berant (ACL 2023).
- **Primary source:** *Diverse Demonstrations Improve In-Context Compositional Generalization* — Itay Levy, Ben Bogin, Jonathan Berant (ACL 2023 (Long Papers, pp. 1401-1422)) · https://aclanthology.org/2023.acl-long.47/
- **Original evidence:** Cover-LS / diverse substructure set-cover selection improves compositional generalization by +5 to +14 pp over similarity-only retrieval on COGS, GeoQuery, and SMCalFlow-CS (Tables 1-3).
- **Mechanism:** Tag each sgd_fit candidate and query with binary pragmatic-syntactic substructure atoms (negation_word, numeric_value, time_span, side_question, value_echo, explicit_affirm, slot_mismatch_hint); run greedy weighted set-cover to select k=4 class-balanced sgd_fit exemplars maximizing uncovered query atoms (prioritizing negation-containing allow traps when negation tokens appear!).
- **Adaptation to multi-turn tool admissibility:** Prevents lexical-negation false holds by ensuring demonstrations cover both negation-preserving allows and implicit-override holds.
- **Baseline:** `B4_random_icl` — B4_random_icl and 057 similarity-only KATE.
- **Preregistered prediction:** Reduces false holds on negation traps and improves worst-coding J by >= +0.06 or matched pairs by >= +3 over B4_random_icl with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if Cov-R substructure set-cover fails to beat B4_random_icl by >= +0.06 worst-coding J, >= 5 pp FPR drop, or >= +3 matched pairs, or violates delta_FRR <= +5 pp.

### [070] (Order 35, Wave 4) MMR / CEIL Diverse Exemplar Selection (Maximal Marginal Relevance)
- **Family:** `demonstration_selection` · **Disposition:** `deduplicated_replaced`
- **Mapping note:** Replaced cross-track TripPy candidate 070 with canonical MMR/CEIL diverse demonstration selection (Ye et al., ICML 2023; Carbonell & Goldstein, SIGIR 1998).
- **Primary source:** *Compositional Exemplars for In-context Learning (CEIL) / Maximal Marginal Relevance* — Jiacheng Ye, Zhiyong Wu, Jiangtao Feng, Tao Yu, Lingpeng Kong (ICML 2023) / Jaime Carbonell, Jade Goldstein (SIGIR 1998) (ICML 2023 (PMLR v202, pp. 39818-39833)) · https://proceedings.mlr.press/v202/ye23c.html
- **Original evidence:** Balancing relevance and inter-exemplar diversity via DPP/MMR outperforms top-k similarity retrieval across 12 NLU, QA, and semantic parsing tasks (+2 to +9 pp over EPR/kNN, Tables 1-2).
- **Mechanism:** Using L2-normalized all-MiniLM-L6-v2 embeddings of sgd_fit, greedily select k=4 class-balanced exemplars maximizing lambda * cos(e_x, e_d) - (1 - lambda) * max_{d' in S} cos(e_d, e_{d'}) with lambda = 0.60, suppressing redundant near-duplicate confirmation phrasing.
- **Adaptation to multi-turn tool admissibility:** Eliminates repetitive demonstration templates that amplify recency and majority-class collapse on unseen tool schemas.
- **Baseline:** `B4_random_icl` — B4_random_icl and 057 pure-similarity KATE.
- **Preregistered prediction:** Improves worst-coding J by >= +0.06 over B4_random_icl or >= +3 matched pairs with <= +0.05 delta_FRR.
- **Preregistered falsifier:** Falsified if MMR diverse selection fails to gain >= +0.06 worst-coding J, >= 5 pp FPR drop, or >= +3 matched pairs over B4_random_icl, or violates delta_FRR <= +5 pp.
