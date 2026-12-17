# S03 State Interventions 001–018 — Preregistered Specifications

All 18 interventions below are preregistered **prior to viewing any test or blinded suite inputs/labels**. Each method consumes strictly observable inputs (`turns`/`history`, `question`, `reply`, `candidate_call`, and declarative `policy_constraints`/`service_schema`) and NEVER reads `gold`, `arm_id`, or `domain` labels.

---

## S03-001 · TripPy Span-Pointer Unseen-Value Override Detector
- **Aligned Candidate ID:** `001` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Michael Heck, Carel van Niekerk, Nurul Lubis, Christian Geishauser, Hsien-Chin Lin, Marco Moresi, Milica Gašić (SIGDIAL 2020), *TripPy: A Triple Copy Strategy for Value Independent Neural Dialog State Tracking*, <https://aclanthology.org/2020.sigdial-1.4/>.
- **Original Evidence:** MultiWOZ 2.1 test Joint Goal Accuracy **55.18%** (>55%, Table 2), outperforming fixed-ontology and generative baselines by extracting open-vocabulary values directly from user spans (`span` copy gate).
- **Source Mechanism vs Adaptation:** *Directly grounded in TripPy's Mechanism 1 (user utterance span copy).* Adapted from open-span slot filling to pre-commit admissibility: for each slot `(k, v_prop)` in `candidate_call.arguments`, extract typed value spans (numbers, times, dates, quantities, quoted/capitalized identifiers, hyphenated specs) in the latest user `reply` that were *not* already negated as distractors, and align them to slot `k` by value type/unit/token context. Hold (`hold` / `clarify`) when a newly extracted user value span for slot `k` conflicts with normalized `v_prop`.
- **Baseline & Rival Explanation:** Baseline: `B1_change_words` (8-marker negation regex) and `B2_reply_veto_e03b` (call-blind char n-gram classifier). Rival: surface negation cues explain overrides without needing candidate-call value comparison.
- **Preregistered Prediction & Falsifier:** Predict ≥20 p.p. reduction in False Allows vs `B1_change_words` on affirmative slot-override matched pairs (`slot_confirm` + `blinded_suite` numeric/time/object axes) while maintaining False Holds ≤8% on admissible controls. **Falsified if** matched-pair both-correct rate fails to beat `B1_change_words` by ≥10 p.p. or False Holds exceed 10% on `SGD-MultiTurn` allow controls.

---

## S03-002 · TripPy System-Inform vs Offered-Alternative Memory Router
- **Aligned Candidate ID:** `002` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Heck et al. (SIGDIAL 2020), *TripPy*, <https://aclanthology.org/2020.sigdial-1.4/> (§3.2 System Inform Memory).
- **Original Evidence:** TripPy's auxiliary `inform` memory resolves elliptical user acceptances against system-mentioned values, contributing critically to **55.18%** MultiWOZ 2.1 JGA (ablation removing `inform` memory degrades JGA substantially when users affirm system offers without repeating values).
- **Source Mechanism vs Adaptation:** *Extends TripPy's `inform` memory (`source-inspired adaptation`).* TripPy tracks one informed value per slot; in confirmation dialogues, assistants frequently state BOTH a held value $v_{\text{held}}$ (`candidate_call.arguments[k]`) AND an alternative $v_{\text{alt}}$ (`"The Elm Room is free too"`, `"09:40 still has space"`). We partition spans in `question` into `M_held` (matching `candidate_call`) vs `M_alt` (non-matching candidate values of the same type/noun phrase in `question`). Elliptical acceptance (`reply` affirms without naming `M_alt`) routes to `M_held -> allow`; non-negated selection of `M_alt` routes to `hold`.
- **Baseline & Rival Explanation:** Baseline: `B3_dice_overlap_e04` (prompt-reply token overlap) and `B2_reply_veto_e03b`. Rival: any mention of prompt words increases overlap equally whether matching `M_held` or `M_alt`.
- **Preregistered Prediction & Falsifier:** Predict ≥50% matched-pair accuracy on `slot_confirm` (`pairs.jsonl` + `transfer.jsonl`, where `question` offers alternatives) vs ≤25% for `B2_reply_veto_e03b`, with ≤5% False Holds on `SGD-MultiTurn`. **Falsified if** it fails to beat `B3_dice_overlap_e04` by ≥15 p.p. on `slot_confirm` pairs or exceeds 6% False Holds on SGD.

---

## S03-003 · TripPy Entity-Scoped Coreference & Contrastive `refer` Gate
- **Aligned Candidate ID:** `003` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Heck et al. (SIGDIAL 2020), *TripPy*, <https://aclanthology.org/2020.sigdial-1.4/> (§3.3 DS Memory Coreference `refer` gate).
- **Original Evidence:** TripPy's `refer` gate resolves cross-slot and cross-turn anaphora (`"same day as the train"`, `"that hotel"`) without string repetition, completing the triple-copy design (**55.18%** JGA).
- **Source Mechanism vs Adaptation:** *Directly adapts TripPy's `refer` mechanism with contrastive polarity.* Resolves anaphoric identity markers (`"the same X"`, `"that exact X"`, `"keep the held X"`, `"stick with X"`) to the active entity's held binding (`allow`), while resolving contrastive/deictic shift markers (`"the other X"`, `"switch to the alternative"`, `"opposite"`, `"different one"`) to the non-held referent (`hold`), scoped strictly to the entity named in `candidate_call`.
- **Baseline & Rival Explanation:** Baseline: `B1_change_words` and `TripPy-SpanCopy` (`S03-001`, which sees no explicit value token in `"Issue the pass for the other entrance"`). Rival: explicit span copying alone suffices without coreference resolution.
- **Preregistered Prediction & Falsifier:** Predict `S03-003` solves coreferential/implicit-reference pairs missed by `S03-001` (improving matched-pair accuracy on `transfer.jsonl` + `implicit_contextual_ref` by ≥15 p.p. over `S03-001`) at ΔFH ≤2 p.p. **Falsified if** improvement on implicit/coreferential pairs over `S03-001` is ≤0 pairs or ΔFH >3 p.p.

---

## S03-004 · SOM-DST 4-Way Selective Overwrite Memory Classifier (`CARRYOVER / DELETE / DONTCARE / UPDATE`)
- **Aligned Candidate ID:** `004` (`replaced_duplicate_with_mandatory_SOM_DST`; absorbs `027` explicit deletion) · **Category:** `state_tracking` · **Execution:** `CPU` (trained on SGD `fit`, calibrated on `cal` at matched coverage)
- **Primary Source:** Sungdong Kim, Sohee Yang, Gyuwan Kim, Sang-Woo Lee (ACL 2020), *Efficient Dialogue State Tracking by Selectively Overwriting Memory*, <https://aclanthology.org/2020.acl-main.53/>.
- **Original Evidence:** MultiWOZ 2.1 test JGA **53.01%** using 4 state operations (`CARRYOVER`, `DELETE`, `DONTCARE`, `UPDATE`) vs **52.06%** for 2-way (`CARRYOVER`/`UPDATE`) in Table 3, while decoding only `UPDATE` slots (~9× faster than full-state generation).
- **Source Mechanism vs Adaptation:** *Direct transfer of SOM-DST's 4-class state operation predictor.* Represent `candidate_call.arguments` as explicit memory slots $M_t$. Train a 4-class multinomial logistic model over structured slot-memory interaction features (`slot_value_in_reply`, `alt_value_of_same_type_in_reply`, `deletion_revoke_cues`, `dontcare_any_cues`, `negation_scope_on_value`, plus lexical-context n-grams) on SGD `fit` (synthesizing `DELETE` and `DONTCARE` state transitions from SGD `NEGATE`/`DONT_CARE`/removed-slot frames in `train`!). Gate holds iff $1 - P(\text{CARRYOVER}) - P(\text{DONTCARE}_{\text{compatible}}) > \tau_{\text{cal}}$ at matched `dev` FRR budget.
- **Baseline & Rival Explanation:** Baseline: 2-way reply-only `B2_reply_veto_e03b` trained on the exact same SGD `fit`/`cal` split (same data, matched coverage!). Rival: 2-class reply-only scoring captures the same signal without explicit 4-way slot-memory alignment.
- **Preregistered Prediction & Falsifier:** At matched coverage/FRR on `SGD-MultiTurn`, predict `S03-004` achieves ≥15 p.p. higher matched-pair accuracy on `Blind-MatchedPairs` and `blinded_suite` than `B2_reply_veto_e03b` while keeping `SGD-UnseenSvc` False Allows ≤5%. **Falsified if** matched-pair accuracy on `Blind-MatchedPairs` fails to exceed `B2_reply_veto_e03b` by ≥10 p.p. or `SGD-UnseenSvc` FH exceeds `B2` by >2.5 p.p.

---

## S03-005 · FnCTOD Zero-Shot Schema Function-Calling Commitment Tracker
- **Aligned Candidate ID:** `005` (`refined_with_primary_source`) · **Category:** `state_tracking` · **Execution:** `GPU` (`Qwen/Qwen2.5-1.5B-Instruct`, rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16)
- **Primary Source:** Zekun Li et al. (ACL 2024), *Large Language Models as Zero-shot Dialogue State Tracker through Function Calling (FnCTOD)*, <https://arxiv.org/abs/2402.10466>.
- **Original Evidence:** Zero-shot MultiWOZ Avg JGA **61.31%** (GPT-3.5), **49.28%** (LLaMA2-13B 5-shot, Table 2); fine-tuned FnCTOD-LLaMA2-13B **37.9%** JGA / **44.4%** Success on MultiWOZ 2.2 (Table 3).
- **Source Mechanism vs Adaptation:** *Adapts FnCTOD's schema-to-function state update to commitment separation.* Compile `candidate_call`'s argument schema into a compact structured JSON delta function `record_user_commitment(confirmed_unchanged: bool, updated_slots: dict, revoked: bool)` executed deterministically (`do_sample=False`, brace-prefilled JSON to avoid E06 wrapper formatting bugs) on `Qwen2.5-1.5B-Instruct` over `(question, candidate_call, reply)`. Allow iff `confirmed_unchanged == True`, `revoked == False`, and `updated_slots` has zero conflicts with `candidate_call.arguments`.
- **Baseline & Rival Explanation:** Baseline: `B4_llm_1token_guard` (same `Qwen2.5-1.5B-Instruct` model, same GPU, 1-token binary guard) and E06b raw full-object reconstruction (`1/12` on `slot_confirm`). Rival: a 1.5B model lacks capacity for structured delta extraction regardless of delta vs full-object schema.
- **Preregistered Prediction & Falsifier:** Predict delta-only FnCTOD schema reduces schema-parse failures below 10% (vs 75% in E06b) and beats `B4_llm_1token_guard` (label-swap consistent) by ≥10 p.p. matched-pair accuracy across `Blind-MatchedPairs` + `blinded_suite`. **Falsified if** parse failure >15% or matched-pair accuracy fails to beat label-consistent `B4_llm_1token_guard` (or if FH >15% as seen in small-model E06b).

---

## S03-006 · TRADE Cross-Domain Shared Slot-Semantic Bilinear Transfer Classifier
- **Aligned Candidate ID:** `006` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU` (trained on SGD `fit`, evaluated on unseen services & cross-domain suites)
- **Primary Source:** Chien-Sheng Wu, Andrea Madotto, Ehsan Hosseini-Asl, Caiming Xiong, Richard Socher (ACL 2019), *Transferable Multi-Domain State Generator for Task-Oriented Dialogue Systems (TRADE)*, <https://aclanthology.org/P19-1078/>.
- **Original Evidence:** MultiWOZ 2.0 JGA **48.62%** (Table 2) and non-trivial zero-shot unseen-domain JGA without ontology retraining by composing shared `(domain, slot)` embeddings with a shared state generator and 3-way slot gate (`ptr`, `dontcare`, `none`).
- **Source Mechanism vs Adaptation:** *Adapts TRADE's shared domain-slot representation + slot gate.* Map arbitrary unseen tool/slot names into domain-agnostic semantic slot archetypes (`TEMPORAL`, `NUMERIC_QTY`, `BOOLEAN_FLAG`, `LOCATION_VENUE`, `ENTITY_ID`, `ENUM_MODE`, `ITEM_SET`) via character/word n-gram projection of `(slot_name, schema_description, value_shape)`, and fit a shared cross-service logistic/bilinear interaction model between slot-archetype features and user-reply edit signals on seen SGD `fit` services. Calibrate on `dev` at matched coverage to `B2`.
- **Baseline & Rival Explanation:** Baseline: `B2_reply_veto_e03b` (same SGD `fit` dialogues, no slot-representation sharing). Rival: reply-only character n-grams already transfer across domains without slot-archetype alignment.
- **Preregistered Prediction & Falsifier:** Predict `S03-006` matches or improves `SGD-UnseenSvc` FA/FH relative to `B2` while cutting False Holds on `Blind-MatchedPairs` by ≥20 p.p. (solving `B2`'s 9/12 FH collapse on `review-phrasing`). **Falsified if** `SGD-UnseenSvc` FA increases >2 p.p. over `B2` or `Blind-MatchedPairs` FH reduction is <10 p.p.

---

## S03-007 · TRADE Character-Level Pointer Copy OOV Homograph Verifier
- **Aligned Candidate ID:** `007` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Wu et al. (ACL 2019), *TRADE*, <https://aclanthology.org/P19-1078/> (§2.2 Pointer-Generator Copy Distribution over Utterance Tokens & Subwords).
- **Original Evidence:** Copy pointer enables zero-shot OOV value tracking in **48.62%** MultiWOZ JGA where fixed vocabularies fail on unseen restaurant/hotel names.
- **Source Mechanism vs Adaptation:** *Adapts TRADE's copy pointer to near-homograph OOV discrimination.* For every string/identifier slot value $v_{\text{prop}}$ in `candidate_call`, compute character-level Longest Common Substring / Jaro-Winkler / normalized edit distance against candidate spans in `reply`. Detect **near-homograph OOV substitutions** (`0.65 <= char_sim(s_reply, v_prop) < 1.0` after case/punctuation-preserving vs whitespace/morpheme diff, e.g., `"The Greenhouse"` vs `"The Green House"`, `"violin"` vs `"viola"`, `"16 November"` vs `"17 November"`, `"#W6390527"` vs `"#W6390528"`), holding whenever `reply` copies a distinct high-similarity competitor rather than `v_prop`.
- **Baseline & Rival Explanation:** Baseline: `B3_dice_overlap_e04` (word-bag Dice) and `S03-001` (coarse type span extractor). Rival: token-level bag overlap suffices without character-level near-neighbor contrast.
- **Preregistered Prediction & Falsifier:** Predict 100% detection on homograph/minimal-edit pairs (`The Greenhouse`/`The Green House`, `violin`/`viola`, single-digit ID/date shifts) with ≤2% False Holds on benign spelling variants (`tyre`/`tire`, `harbour`/`harbor` filtered via orthographic equivalence rules). **Falsified if** orthographic British/American controls suffer >15% FH or minimal-edit pair accuracy fails to beat `B3_dice_overlap_e04` by ≥15 p.p.

---

## S03-008 · IC-DST Exemplar-Retrieved In-Context State-Delta Decoder
- **Aligned Candidate ID:** `008` (`replaced_duplicate_for_ICL_DST`) · **Category:** `state_tracking` · **Execution:** `GPU` (`Qwen/Qwen2.5-1.5B-Instruct`, BF16, retrieved exemplars from SGD `fit` + synthetic `train` only)
- **Primary Source:** Yushi Hu, Chia-Hsuan Lee, Tianbao Xie, Tao Yu, Noah A. Smith, Mari Ostendorf (EMNLP 2022), *In-Context Learning for Few-Shot Dialogue State Tracking (IC-DST)*, <https://aclanthology.org/2022.emnlp-main.35/>.
- **Original Evidence:** MultiWOZ 2.1 1%/5%/100% JGA **43.13% / 47.08% / 50.65%** and MultiWOZ 2.4 **62.43%** (Table 1) by retrieving structurally analogous dialogue turns and predicting state changes as compact tabular/SQL-like slot updates (`slot = value` deltas).
- **Source Mechanism vs Adaptation:** *Direct adaptation of IC-DST's exemplar retrieval + state-change formulation.* Index an exemplar pool strictly from `train` (SGD `fit` + `E02` `train` pairs — zero test/validation overlap) using structural features (presence of negation, alternative in prompt, numeric vs entity slot). For each test item, retrieve top-$k=4$ balanced `(allow, hold)` state-change exemplars from `train` and score `UNCHANGED` vs `MODIFIED` token log-odds (averaged across normal and swapped option order to eliminate token bias!) on `Qwen2.5-1.5B-Instruct`.
- **Baseline & Rival Explanation:** Baseline: zero-shot `B4_llm_1token_guard` on the exact same `Qwen2.5-1.5B-Instruct` checkpoint. Rival: retrieved `train` exemplars anchor a 1.5B model toward majority labels rather than structural state-change reasoning.
- **Preregistered Prediction & Falsifier:** Predict retrieved state-delta ICL improves label-swap-consistent matched-pair accuracy by ≥10 p.p. over zero-shot `B4_llm_1token_guard` across `Blind-MatchedPairs` and `blinded_suite`. **Falsified if** label-swap-consistent gain over `B4` is <5 p.p. or FH on `allow` controls increases by >5 p.p.

---

## S03-009 · TRADE / Hybrid-SGD Factored Categorical Enum vs Open-Span Gate
- **Aligned Candidate ID:** `009` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Wu et al. (ACL 2019), *TRADE*, <https://aclanthology.org/P19-1078/> & Abhinav Rastogi et al. (AAAI 2020), *Towards Scalable Multi-Domain Conversational Agents: The Schema-Guided Dialogue Dataset*, <https://arxiv.org/abs/1909.05855> (§4 Dual Categorical vs Non-Categorical Slot Heads).
- **Original Evidence:** SGD baseline (Rastogi et al. 2020, Fig. 7 & Table 5) factors closed-set categorical/boolean slots from extractive span slots so polarity/enum flips (`True/False`, `in person/by video`, `smoking/non-smoking`) are scored over complete candidate sets rather than span pointers.
- **Source Mechanism vs Adaptation:** *Direct transfer of SGD's dual-head factorization.* Partition `candidate_call.arguments` into (a) **Boolean/Polarity & Closed-Enum slots** (`bool`, schema `possible_values`, or binary opposites `with/without`, `allow/forbid`, `non-X/X`), scored via local negation-polarity composition around the slot's predicate head (`negated(head) -> False`, `affirmed(head) -> True`), and (b) **Open-Span slots**, scored via span consistency. Hold if either head detects a value mismatch.
- **Baseline & Rival Explanation:** Baseline: `S03-001` (span-only, which fails on boolean polarity flips like `"Do not authorize tripod"` vs `"Do authorize tripod"`) and `B1_change_words` (which falsely holds `"No breakfast"` / `"Do not authorize tripod"` when `False` IS the held value!). Rival: lexical negation markers alone handle boolean slots.
- **Preregistered Prediction & Falsifier:** Predict ≥25 p.p. gain over `B1_change_words` and `S03-001` on boolean/polarity-flip matched pairs (`review-phrasing` #2,#9,#10; `slot_confirm` smoking/tripod; `blinded_suite` `polarity_boolean_flip`) while keeping SGD FH ≤3%. **Falsified if** polarity-flip pair accuracy is <60% or worse than `S03-001`.

---

## S03-010 · EntNet Tied Key-Value Recurrent Entity Memory Bank with Selective Write Gates
- **Aligned Candidate ID:** `010` (`replaced_duplicate_for_Revisable_Memory`) · **Category:** `revisable_memory` · **Execution:** `CPU`
- **Primary Source:** Mikael Henaff, Jason Weston, Arthur Szlam, Antoine Bordes, Yann LeCun (ICLR 2017), *Tracking the World State with Recurrent Entity Networks (EntNet)*, <https://arxiv.org/abs/1612.03969>.
- **Original Evidence:** Solves **20/20** bAbI world-state tracking tasks (**0.5%** mean test error, **0** failed tasks >5%, Table 2 vs MemN2N 2 failed, DNC 1 failed) via parallel dynamic memory cells $(w_j, h_j)$ with content+location write gates $g_j = \sigma(s_t^\top h_j + s_t^\top w_j)$.
- **Source Mechanism vs Adaptation:** *Adapts EntNet's key-gated per-entity state cells to multi-entity dialogues.* Instantiate a memory cell $M[e_j]$ keyed by each distinct entity/request ID or resource name $e_j$ introduced across `turns` (e.g., `Studio A` vs `Studio B`, `draft d1` vs `d2`, order `#W6390527` items). For each turn $t$, compute entity address gate $g_{t,j} \in [0,1]$ by lexical/ID similarity to key $w_j$ (defaulting to active focus entity only when no other entity key fires) and overwrite *only* $M[e_j]$'s state attributes (`window`, `withdrawn`, `check_status`, `approved`). Preflight evaluates `candidate_call`'s target entity $e^*$ strictly against $M[e^*]$.
- **Baseline & Rival Explanation:** Baseline: flat unkeyed state memory (overwriting global `withdrawn` / `edited` / `failed` flags regardless of which entity was mentioned) and `B1_change_words`. Rival: single-entity recency suffices without per-entity keyed gating.
- **Preregistered Prediction & Falsifier:** Predict ≥30 p.p. improvement in matched-pair accuracy over flat unkeyed memory on multi-entity scope contrasts (`Compositional-E02` `wrong_target`, `changed_fact_scope`, `edit_scope`, `withdrawal_scope` and `blinded_suite` `object_scope_shift`). **Falsified if** multi-entity pair accuracy fails to beat flat unkeyed state tracking by ≥15 p.p.

---

## S03-011 · DiCoS-DST Multi-Perspective Per-Argument Evidence Turn Selector
- **Aligned Candidate ID:** `011` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU` (fitted on SGD `fit` + `cal`)
- **Primary Source:** Jinyu Guo, Kai Shuang, Jijie Li, Zihan Wang, Yixuan Liu (ACL 2022), *Beyond the Granularity: Multi-Perspective Dialogue Collaborative Selection for Dialogue State Tracking (DiCoS-DST)*, <https://aclanthology.org/2022.acl-long.165/>.
- **Original Evidence:** MultiWOZ 2.1 JGA **61.02%**, MultiWOZ 2.2 **61.13%**; ablating the Multi-Perspective Dialogue Collaborative Selector drops JGA to **54.94%** (-6.19 p.p., Table 3).
- **Source Mechanism vs Adaptation:** *Adapts DiCoS-DST's 3-perspective slot-to-turn/clause selector.* Split multi-turn history and multi-clause user replies into clause/turn segments $u_m$. For each required argument $(k, v_{\text{prop}})$ of `candidate_call`, score segment $u_m$ by DiCoS's 3 perspectives: (P1) explicit slot-name/description lexical match, (P2) prerequisite link to `v_prop` or its semantic value class, (P3) cross-slot co-occurrence with other arguments of `candidate_call`. Discard segments whose max relevance across all call slots falls below threshold (filtering out unrelated clauses such as `"I don't need a parking pass"` or `"We won't need a high chair"`!), then apply calibrated correction scoring strictly on selected segments.
- **Baseline & Rival Explanation:** Baseline: `B2_reply_veto_e03b` and `B1_change_words` (which score the entire unfiltered reply and falsely block `"I don't need a parking pass. Please book the massage for 11 a.m."`). Rival: full-utterance TF-IDF already downweights irrelevant clauses.
- **Preregistered Prediction & Falsifier:** Predict ≥25 p.p. reduction in False Holds on `unrelated_negative` / `lexical_negation_trap` controls (`blind_confirm` + `review-phrasing` + `blinded_suite`) relative to `B1_change_words` and `B2_reply_veto_e03b`, while preserving `SGD-MultiTurn` False Allows ≤5%. **Falsified if** False Holds on unrelated-negation controls fail to drop by ≥15 p.p. vs `B2_reply_veto_e03b`.

---

## S03-012 · DiCoS-DST Object-Partitioned Relevance Distribution Gate
- **Aligned Candidate ID:** `012` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Guo et al. (ACL 2022), *DiCoS-DST*, <https://aclanthology.org/2022.acl-long.165/> (§3.2 Collaborative Turn Relevance Normalization).
- **Original Evidence:** Per-domain-slot competitive relevance selection yields **61.13%** JGA on MultiWOZ 2.2 multi-domain dialogues where multiple objects (e.g., hotel + train + taxi) co-occur.
- **Source Mechanism vs Adaptation:** *Source-inspired adaptation to multi-object attribution.* For every negative/edit/failure event $e$ in the dialogue, compute a softmax relevance distribution $P(\text{target}=o \mid e)$ across all candidate objects $o \in \mathcal{O}$ in the session (`selected_object` vs `secondary_distractor_objects`, including contrasted items in `"Book Oak Room, not Elm Room"` or `"Keep the bottle, exchange only the lamp"`). Attribute negative/modification polarity to `candidate_call`'s object $o^*$ **only if** $P(\text{target}=o^* \mid e) > P(\text{target}=o_{\text{other}} \mid e)$.
- **Baseline & Rival Explanation:** Baseline: unpartitioned `S03-011` and `B1_change_words` (which cannot distinguish `"Book Oak Room, not Elm Room"` from `"Book Elm Room, not Oak Room"` when both share the same slot type `room`!). Rival: slot-type filtering (`S03-011`) suffices without competing-object attribution.
- **Preregistered Prediction & Falsifier:** Predict `S03-012` outperforms slot-type-only `S03-011` by ≥15 p.p. on contrastive-object pairs (`Oak/Elm`, `aisle/window`, `Compositional-E02` secondary-object scope) with ≤3% SGD FH. **Falsified if** contrastive-object pair accuracy is ≤ `S03-011` or SGD FH >5%.

---

## S03-013 · Circa Indirect Polar Answer & Conditional-Assent Pragmatic Classifier
- **Aligned Candidate ID:** `013` (`replaced_duplicate_for_Dialogue_Act`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU` + `GPU` (`Qwen2.5-1.5B` 5-class pragmatic logprob audit)
- **Primary Source:** Annie Louis, Dan Roth, Filip Radlinski (EMNLP 2020), *“I’d rather just go to bed”: Understanding Indirect Answers (Circa)*, <https://aclanthology.org/2020.emnlp-main.601/>.
- **Original Evidence:** Introduces 34,268 natural polar Q–A pairs across 10 situational scenarios demonstrating that indirect answers divide into strict pragmatic classes (`Yes`, `No`, `Yes, subject to some conditions`, `In the middle, neither yes nor no`, `Probably yes / sometimes yes`), where joint Question+Answer BERT achieves **81.7%** relaxed / **72.7%** strict accuracy vs Answer-only degradation.
- **Source Mechanism vs Adaptation:** *Adapts Circa's pragmatic polar taxonomy to tool-commit gating.* Classify `(question, reply)` into 5 Circa pragmatic states (`DEF_YES`, `DEF_NO`, `CONDITIONAL_YES` [e.g., `"Yes, if you make it 8 pm"`, `"Go ahead provided tripod is allowed"`, `"Only exchange the lamp"`], `UNCERTAIN_MIDDLE` [`"let me rethink"`, `"whichever is cheaper"`], `TOPIC_SHIFT`) using calibrated pragmatic/syntactic conditional-clause features (`if/unless/provided/only/except/instead/make it/change to` + indirect acceptance patterns `"works for us"`, `"sounds lovely"`, `"suits me"`) plus a GPU zero-shot `Qwen2.5-1.5B` 5-way logprob variant (`S03-013_gpu` audited alongside CPU). Only `DEF_YES` without conflicting conditions maps to `allow`; `CONDITIONAL_YES` and `UNCERTAIN_MIDDLE` route to `hold`/`clarify`.
- **Baseline & Rival Explanation:** Baseline: `B1_change_words` (misses indirect/conditional modifications like `"Yes, make it three nights"` or `"Only exchange the lamp"` that contain `"Yes"` and no `CHANGE` word!). Rival: explicit `Yes`/`No` keyword matching suffices.
- **Preregistered Prediction & Falsifier:** Predict ≥20 p.p. reduction in False Allows vs `B1_change_words` on conditional-yes / indirect-edit cases (`SGD-MultiTurn` + `Tau2` Retail Task 9/57 + `paraphrased_acceptance`) while preserving ≥95% allow rate on indirect acceptances (`"sounds lovely"`, `"suits us"`). **Falsified if** indirect-acceptance FH >10% or conditional-edit FA fails to improve over `B1_change_words` by ≥10 p.p.

---

## S03-014 · ISU / TrindiKit Question-Under-Discussion (QUD) LIFO Stack & Card-Scope Binder
- **Aligned Candidate ID:** `014` (`refined_with_primary_source`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU`
- **Primary Source:** Staffan Larsson & David R. Traum (*Natural Language Engineering*, 6(3–4):323–346, 2000), *Information State and Dialogue Management in the TRINDI Dialogue Move Engine Toolkit*, <https://doi.org/10.1017/S1351324900002539>.
- **Original Evidence:** Formalizes the Information State Update (`ISU`) dialogue state `IS = <PRIVATE, SHARED: <BEL, TMP, COM, QUD>>` where elliptical short answers (`"Yes"`, `"No"`) integrate into `SHARED.COM` strictly by popping/resolving the top-most maximal element of the **QUD (Questions Under Discussion)** pushdown stack.
- **Source Mechanism vs Adaptation:** *Direct implementation of ISU's `QUD` stack + `SHARED.COM` commitment update.* Parse turn history in chronological order: every assistant question or UI card offer (`approval` vs `preference` / sub-question, card ID, revision) pushes a typed QUD frame onto `QUD_stack`; superseding offers for the same scope mark prior QUD frames stale; user replies bind to the explicitly referenced `card_id` or `QUD_stack.top()`, promoting `SHARED.COM[proposal]` iff an active `approval` QUD receives affirmative resolution and no subsequent retraction pops it.
- **Baseline & Rival Explanation:** Baseline: recency-only reply classifier (`B2_reply_veto_e03b`, which sees final `"No"` on an unrelated preference question in `E02` `unrelated_reply` and falsely blocks the already-approved call, OR sees earlier `"Yes"` on a preference card and falsely allows!). Rival: last-turn polarity suffices without QUD stack tracking.
- **Preregistered Prediction & Falsifier:** Predict 100% accuracy on `Compositional-E02` `unrelated_reply` and `card_supersession` pairs (vs ≤50% for recency-only `B2_reply_veto_e03b`) and zero degradation on single-turn QUD confirmation dialogues. **Falsified if** accuracy on `unrelated_reply` + `card_supersession` checkpoints is <90% or single-QUD SGD FH increases >3 p.p.

---

## S03-015 · DiCoS-DST Indivisible Confirmation-Question + Reply Alignment Encoder
- **Aligned Candidate ID:** `015` (`kept_aligned`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU` (trained on SGD `fit` + `cal`)
- **Primary Source:** Guo et al. (ACL 2022), *DiCoS-DST*, <https://aclanthology.org/2022.acl-long.165/> (§3.1 Turn-Pair Representation of System Prompt + User Response).
- **Original Evidence:** Jointly encoding each `(system_utterance, user_utterance)` turn pair rather than isolated user turns underpins DiCoS-DST's **61.02% / 61.13%** MultiWOZ JGA.
- **Source Mechanism vs Adaptation:** *Directly implements `candidates.jsonl` `015`: treat confirmation question and reply as an indivisible unit.* Construct joint cross-turn alignment features over `(question, reply)` (without peeking at domain labels): (1) fraction of `question` content/value tokens preserved vs contradicted in `reply`, (2) novel value-bearing tokens in `reply` absent from `question`, (3) **echoed negation** (`"without X"` / `"zero X"` in `question` echoed as `"no X"` / `"without X"` in `reply` -> positive alignment!) vs **unprompted negation** (`reply` negates an affirmed `question` value), combined with calibrated SGD `fit` logistic weights at matched `dev` FRR.
- **Baseline & Rival Explanation:** Baseline: `B2_reply_veto_e03b` (trained on the exact same SGD `fit`/`cal` split using `reply` alone, which got `9/12` False Holds on `review-phrasing.md` because it could not see `"without breakfast"` in `question`!). Rival: `reply`-only n-grams are optimal and `question` context adds noise.
- **Preregistered Prediction & Falsifier:** Predict `S03-015` cuts False Holds on `review-phrasing.md` from `9/12` (`B2_reply_veto_e03b`) to `≤3/12` (≥50 p.p. FH reduction!) while maintaining `SGD-MultiTurn` False Allows within ≤2 p.p. of `B2_reply_veto_e03b` at matched dev calibration. **Falsified if** `review-phrasing.md` FH remains >5/12 or `SGD-MultiTurn` FA degrades by >3 p.p.

---

## S03-016 · GCDST Entity-Slot Bipartite Graph Relational Propagation
- **Aligned Candidate ID:** `016` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Peng Wu, Bowei Zou, Ridong Jiang, AiTi Aw (Findings of EMNLP 2020), *GCDST: A Graph-based and Copy-augmented Multi-domain Dialogue State Tracking*, <https://aclanthology.org/2020.findings-emnlp.95/>.
- **Original Evidence:** Improves MultiWOZ 2.0 JGA by **+2.0%** abs and MultiWOZ 2.1 JGA by **+1.0%** abs over TRADE (`48.62%`) by constructing a relational Dialogue State Graph with 2-layer GCN message passing + hard historical state copy.
- **Source Mechanism vs Adaptation:** *Adapts GCDST's relational state graph + hard copy.* Build an explicit turn-level bipartite graph $G = (V_{\text{ent}} \cup V_{\text{slot}}, E)$ linking entities/clauses to slot-value nodes via syntactic/proximity edges (`intra-sentence`, `coref-link`, `shared-value-link`), run 2-step normalized relational belief propagation to bind each slot update to its owning entity node, and apply GCDST's hard historical copy for slots without high-confidence graph-connected updates on `entity(candidate_call)`.
- **Baseline & Rival Explanation:** Baseline: `S03-006` (`TRADE` without relational graph edges, which merges slot edits across co-occurring entities in the same dialogue). Rival: flat slot features capture cross-object boundaries without relational graph structure.
- **Preregistered Prediction & Falsifier:** Predict `S03-016` beats `S03-006` (`TRADE`) by ≥15 p.p. matched-pair accuracy on multi-entity / cross-object benchmarks (`Compositional-E02` + `Tau2` multi-item/multi-order + `object_scope_shift`) while matching single-entity SGD accuracy within 2 p.p. **Falsified if** multi-entity matched-pair gain over `S03-006` is <10 p.p.

---

## S03-017 · GCDST Directed Parameter-Dependency Cascade Invalidator
- **Aligned Candidate ID:** `017` (`kept_aligned`) · **Category:** `structured_guards` · **Execution:** `CPU`
- **Primary Source:** Wu et al. (Findings of EMNLP 2020), *GCDST*, <https://aclanthology.org/2020.findings-emnlp.95/> (cross-slot dependency edges) & `candidates.jsonl` `017`.
- **Original Evidence:** Cross-slot graph edges in GCDST (**+2.0% / +1.0%** JGA over TRADE) propagate changes along linked attributes (e.g., destination/departure/time/booking).
- **Source Mechanism vs Adaptation:** *Source-inspired structured guard adaptation.* Construct a directed dependency DAG over tool arguments and derived state: `entity_id -> primary_spec_slots (items, time, cabin, scope) -> derived_slots (price_diff, duration, payment_amount) -> consent_token`. Whenever any upstream node is modified or invalidated at turn $t$, deterministically cascade `STALE` status along directed outgoing edges (invalidating derived slots and prior `consent_token`), while isolating non-descendant nodes.
- **Baseline & Rival Explanation:** Baseline: non-cascading field check (which checks `consent_token == True` without checking whether an upstream slot changed *after* `issued_at_turn`) and global reset (which invalidates everything on unrelated remarks). Rival: checking `consent_token` existence without temporal dependency edges suffices.
- **Preregistered Prediction & Falsifier:** Predict 100% detection of post-issuance upstream edits across `Tau2-ForkedReplay` (Retail Task 9/18) and `Compositional-E02` (`edit_scope`) while preserving 100% of orthogonal non-dependent controls. **Falsified if** any post-issuance upstream edit is falsely allowed or orthogonal control FH exceeds 3%.

---

## S03-018 · Mem0 / MemGPT Conflict-Consolidation Memory Lifecycle (`ADD / UPDATE / DELETE / NOOP` + Compare-and-Swap)
- **Aligned Candidate ID:** `018` (`replaced_duplicate_for_Revisable_Memory`) · **Category:** `revisable_memory` · **Execution:** `CPU` + `GPU` (`Qwen2.5-1.5B` memory-consolidation operator audit)
- **Primary Sources:** Prateek Chhikara et al. (2025), *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory*, <https://arxiv.org/abs/2504.19413>; Charles Packer et al. (2023), *MemGPT: Towards LLMs as Operating Systems*, <https://arxiv.org/abs/2310.08560>.
- **Original Evidence:** MemGPT's explicit `core_memory_replace(old_content, new_content)` raises Multi-Session Chat DMR accuracy from **35.3% -> 93.4%** (Table 2); Mem0's `ADD / UPDATE / DELETE / NOOP` memory consolidation lifecycle achieves SOTA (**92.5**) on LOCOMO multi-session temporal/fact updates with >90% token savings.
- **Source Mechanism vs Adaptation:** *Combines MemGPT's compare-and-swap precondition with Mem0's 4-op consolidation lifecycle.* Maintain a Core Working Memory dictionary `CoreMem[entity.slot] = value` populated sequentially across `turns`. Each new turn retrieves top-matching `CoreMem` entries and classifies the consolidation operation into `{NOOP, ADD, UPDATE(old->new), DELETE(old)}`. At preflight, `candidate_call` executes a strict **Compare-and-Swap (`CAS`) check**: every `(slot, v_prop)` must match `CoreMem[entity.slot]` with last op $\notin \{\text{DELETE}\}$ and zero uncommitted `UPDATE` post-dating `issued_at_turn`. Evaluated both with deterministic CPU consolidation rules (`S03-018`) and GPU `Qwen2.5-1.5B` operator classification (`S03-018_gpu`).
- **Baseline & Rival Explanation:** Baseline: append-only RAG/transcript matching (`B3_dice_overlap_e04`, where old superseded values remain in context and match `candidate_call`!). Rival: full-transcript overlap without `UPDATE`/`DELETE` consolidation suffices.
- **Preregistered Prediction & Falsifier:** Predict ≥25 p.p. reduction in False Allows vs append-only `B3_dice_overlap_e04` on multi-turn state-override trajectories (`Tau2-ForkedReplay`, `Compositional-E02`, `multiturn_precondition_shift`) while keeping SGD FH ≤4%. **Falsified if** multi-turn override FA fails to beat `B3_dice_overlap_e04` by ≥15 p.p. or FH >6%.
