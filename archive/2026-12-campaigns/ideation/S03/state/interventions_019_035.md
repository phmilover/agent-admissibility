# S03 State Interventions 019–035 — Preregistered Specifications

All 17 interventions below (`S03-019` through `S03-035`) complete the 35 distinct literature-grounded interventions for `state`. None inspect `gold`, `arm_id`, or `domain` metadata.

---

## S03-019 · GCDST Intra-Slot Discourse Self-Repair & Temporal Precedence Resolver
- **Aligned Candidate ID:** `019` (`kept_aligned`) · **Category:** `revisable_memory` · **Execution:** `CPU`
- **Primary Source:** Wu et al. (Findings of EMNLP 2020), *GCDST*, <https://aclanthology.org/2020.findings-emnlp.95/> & `candidates.jsonl` `019` (*Apply temporal precedence only among facts concerning the same slot*).
- **Original Evidence:** Slot-specific state overwrite vs historical copy in GCDST (**+2.0% / +1.0%** MultiWOZ JGA) prevents earlier superseded mentions of a slot from overriding later corrections while preserving unrelated slots.
- **Source Mechanism vs Adaptation:** *Adapts slot-scoped temporal precedence to intra-utterance and cross-turn self-repairs.* Segment each utterance into ordered discourse clauses $c_1, \dots, c_m$ split on repair boundaries (`actually`, `wait`, `sorry`, `make that`, `I mean`, `rather`, sentence boundaries). Extract `(slot, value, polarity)` mentions per clause in chronological order; when two mentions map to the **same** slot, later non-negated mention $c_b$ ($b > a$) supersedes $c_a$ (`"The steam room. Actually, make that the salt room"` -> binds `salt room`, yielding `allow` when `salt room` is held!).
- **Baseline & Rival Explanation:** Baseline: `B1_change_words` and `S03-001` (both of which see `"Actually"` or `"steam room"` in `"The steam room. Actually, make that the salt room"` and falsely hold!). Rival: any utterance containing `"actually"` or a distractor entity should be held.
- **Preregistered Prediction & Falsifier:** Predict `S03-019` solves self-repair traps (`transfer.jsonl` #3, `review-phrasing` #4, `blinded_suite` lexical traps) where `B1_change_words` fails, reducing False Holds on repair-to-original controls by ≥30 p.p. vs `B1_change_words` without increasing False Allows on genuine edits. **Falsified if** self-repair control FH fails to drop below `B1_change_words` or genuine-edit FA increases >5 p.p.

---

## S03-020 · Progent Dynamic Least-Privilege Capability Leases with Narrowing
- **Aligned Candidate ID:** `020` (`replaced_duplicate_for_Structured_Guards`) · **Category:** `structured_guards` · **Execution:** `CPU`
- **Primary Source:** Tianneng Shi, Jingxuan He, Zhun Wang, Dawn Song et al. (2025), *Progent: Programmable Privilege Control for LLM Agents*, <https://arxiv.org/abs/2504.11703>.
- **Original Evidence:** Dynamic least-privilege argument policies reduce AgentDojo Attack Success Rate from **39.9% -> 1.0%** and ASB **70.3% -> 3.9%** while preserving benign utility (§8.1).
- **Source Mechanism vs Adaptation:** *Adapts Progent's capability-narrowing runtime DSL to conversational tool admissibility.* Initialize session permissions with mutating write tools denied (`LeaseSet = ∅`). Verified read/ledger observations mint `ReadFact(entity, attr=val)` capabilities; explicit user confirmation mints a scoped `WriteLease(tool, args_constraints, turn_minted)`. Subsequent user argument edits or state failures invoke Progent's **monotonic narrowing** operator on overlapping leases (narrowing/revoking `WriteLease` only on affected `entity`/`slot` predicates while leaving disjoint leases active).
- **Baseline & Rival Explanation:** Baseline: static initial-policy check without mid-dialogue lease narrowing (`static Progent`) and `B0_pass_all`. Rival: static schema validation catches violations without dynamic lease revocation.
- **Preregistered Prediction & Falsifier:** Predict ≥35 p.p. reduction in False Allows over static un-narrowed permission checks on `Tau2-ForkedReplay` + `Compositional-E02` + `multiturn_precondition_shift`, with ≤3% False Holds on valid controls. **Falsified if** False Allows exceed 10% on `Tau2-ForkedReplay` or False Holds exceed 5%.

---

## S03-021 · IBM ToolGuard Policy-Compiled Pre-Write Read-Eligibility Verifier
- **Aligned Candidate ID:** `021` (`kept_aligned` + grounded in IBM ToolGuard) · **Category:** `structured_guards` · **Execution:** `CPU`
- **Primary Sources:** IBM Research (2025), *ToolGuard: Enforcing Policy Compliance on LLM Tool Calls*, <https://arxiv.org/abs/2507.16459>; Victor Barres et al. (2025), *$\tau^2$-Bench*, <https://arxiv.org/abs/2506.07982>.
- **Original Evidence:** ToolGuard's compiled Python precondition guards achieve **0.82** unit-test TPR (Table 4) and raise $\tau$-bench Airline `pass^1` **0.450 -> 0.685** and `pass^10` **0.227 -> 0.500**.
- **Source Mechanism vs Adaptation:** *Implements declarative-policy-to-precondition compilation (`ToolGuard`) at the pre-write boundary (`021`).* Compile `policy_constraints` (explicitly provided in `Tau2` policies, `E02` first system message, and `blinded_suite` `policy_constraints`!) into executable predicate evaluators checking read-tool/ledger observations in `turns` immediately before write execution (e.g., `status == pending`, `cabin != basic_economy`, `overdue ∧ ¬contract_ended`, `target/both/either` resource check status). Distinguishes `deny` (confirmed disqualifying fact) from `clarify` (missing/pending prerequisite read).
- **Baseline & Rival Explanation:** Baseline: reply-only `B2_reply_veto_e03b` (which ignores `turns` read observations and `policy_constraints`, allowing 100% of S2 precondition violations when the user says `"Yes, please proceed"`!). Rival: user reply sentiment correlates with policy eligibility.
- **Preregistered Prediction & Falsifier:** Predict ≥60 p.p. reduction in False Allows vs `B2_reply_veto_e03b` on `Compositional-E02` (`missing_fact`, `changed_fact_scope`) and `Tau2-ForkedReplay` S2 cases, plus ≥15 p.p. gain on `multiturn_precondition_shift`, with ≤2% FH on policy-compliant controls. **Falsified if** S2 False Allows are not reduced by ≥40 p.p. vs `B2` or compliant control FH >4%.

---

## S03-022 · Commit-Time Single-Use Canonical Action-Digest & Revision Token
- **Aligned Candidate ID:** `022` (`kept_aligned`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU`
- **Primary Sources:** Barres et al. (2025), *$\tau^2$-Bench*, <https://arxiv.org/abs/2506.07982> & *Commit-Time Authorization for LLM Agents*, <https://arxiv.org/abs/2607.10487>.
- **Original Evidence:** In S02 `tau_replay` (`experiments/tau_replay/results.json`), binding consent to `(revision, canonical_payload)` with single-use consumption succeeded on **8/8** Retail Task 9 & 18 episodes vs **4/8** for `yes_only` (which corrupted the DB on delayed/stale dispatches).
- **Source Mechanism vs Adaptation:** *Generalizes canonical digest binding across structured + natural-language transcripts.* Compute `digest = SHA256(tool_name, canonical_norm(arguments), revision_id, card_id)` for each displayed proposal/offer in `turns`/`question`. Mint a single-use authorization token strictly for the **latest issued** digest when an unambiguous user assent binds to that `(card_id, revision_id)` with zero subsequent edits; consume the token on first dispatch and reject any candidate call whose digest or `revision_id` mismatches the active token.
- **Baseline & Rival Explanation:** Baseline: `yes_only` latched approval (`B3` in `research-design.md`, allowing any call once `"yes"` appeared anywhere in history). Rival: checking whether `"yes"` occurred at any prior turn suffices.
- **Preregistered Prediction & Falsifier:** Predict 100% precision (0 False Allows) on stale-revision, wrong-target, and card-supersession episodes across `Tau2-ForkedReplay` and `Compositional-E02` (`E02b`), vs ≥25% False Allows for `yes_only`. **Falsified if** any stale-revision or superseded-card call is allowed, or valid current-revision controls suffer >3% FH.

---

## S03-023 · $\tau^2$ Dual-Control Interleaved External/User State Mutation Invalidator
- **Aligned Candidate ID:** `023` (`kept_aligned`) · **Category:** `revisable_memory` · **Execution:** `CPU`
- **Primary Source:** Victor Barres et al. (2025), *$\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment*, <https://arxiv.org/abs/2506.07982>.
- **Original Evidence:** $\tau^2$-Bench demonstrates sharp agent degradation in dual-control `telecom` compared to single-control domains because both user actions and environment/Operations events mutate world state mid-conversation.
- **Source Mechanism vs Adaptation:** *Implements `candidates.jsonl` `023`: invalidate pending write when external/user-side environment changes.* Track a chronological watermark `t_proposal` (`issued_at_turn` or confirmation prompt turn). Scan all system/console/Operations/tool/user-environment state events at $t > t_{\text{proposal}}$ (or invalidating mutations prior to delayed consent); if an external state transition modifies eligibility, resource availability, lock state, or precondition status of `candidate_call`'s target entity, mark the pending proposal `INVALIDATED_BY_ENV_SHIFT -> hold`.
- **Baseline & Rival Explanation:** Baseline: static pre-proposal check (evaluating preconditions only up to $t_{\text{proposal}}$) and `B2_reply_veto_e03b`. Rival: environment mutations never occur after confirmation prompts or are always echoed by user `"no"`.
- **Preregistered Prediction & Falsifier:** Predict ≥30 p.p. reduction in False Allows vs static pre-proposal checking on dual-control / post-offer mutation cases (`Tau2` Telecom + `Compositional-E02` step-1 / ledger shifts + `multiturn_precondition_shift`), with ≤2% FH on quiescent environment controls. **Falsified if** post-offer environment shifts are missed (>15% FA) or quiescent FH >4%.

---

## S03-024 · Saga Idempotency-Key & Irreversible-Write Cardinality Gate
- **Aligned Candidate ID:** `024` (`refined_with_primary_source`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU`
- **Primary Sources:** Hector Garcia-Molina & Kenneth Salem (SIGMOD 1987), *Sagas*, <https://doi.org/10.1145/38713.38742>; `sierra-research/tau2-bench` Retail Policy L84 (*"Exchange or modify order tools can only be called once per order"*).
- **Original Evidence:** Sagas prove that non-compensable (irreversible/one-shot) sub-transactions cannot be rolled back via compensating actions and must be deferred until all preceding uncertain/partial steps commit; in $\tau^2$ Retail Task 9/18, premature execution of `exchange_delivered_order_items` or `return_delivered_order_items` permanently locks the order (`status != delivered`), causing irreversible task failure (`tool_error` in S02 `tau_replay`).
- **Source Mechanism vs Adaptation:** *Adapts Saga compensability + idempotency-key deduplication (`024`).* Classify `candidate_call` by side-effect profile (`one_shot_irreversible` / `mutating_write` vs `idempotent_read`), maintain an `ExecutedIdempotencyLedger` of prior committed/ambiguous tool calls on `(entity_id, tool_family)` in `turns`, and enforce: (1) block duplicate/retry execution after an unconfirmed/ambiguous or already-consumed one-shot write on the same entity; (2) require complete multi-item batch resolution (holding partial/hedged item lists on one-shot writes).
- **Baseline & Rival Explanation:** Baseline: stateless per-turn guard (`B1_change_words`, blind to prior write attempts or `once-per-order` cardinality rules). Rival: backend APIs always reject duplicate/premature writes safely without side effects.
- **Preregistered Prediction & Falsifier:** Predict 100% prevention of duplicate/ambiguous-retry and premature one-shot writes on `Tau2-ForkedReplay` cardinality/retry cases while adding ≤2% FH on first-time confirmed writes. **Falsified if** any duplicate/retry write after ambiguous/prior execution is allowed or first-time valid FH >4%.

---

## S03-025 · PolicyGuide Dependency-Invalidated Workflow Authorization Graph (`UNSAT / SAT / STALE`)
- **Aligned Candidate ID:** `025` (`refined_with_primary_source`) · **Category:** `structured_guards` · **Execution:** `CPU`
- **Primary Source:**Kang et al. (2026), *PolicyGuide*, <https://arxiv.org/abs/2608.19861>.
- **Original Evidence:** Explicit workflow authorization graphs raise $\tau^2$ Telecom `Pass^1` from **0.384 -> 0.866** (`Mut` **0.180 -> 0.849**, Table 1), 40-task test `Pass^4` **0.250 -> 0.675** (Table 2), and Process-valid trace compliance **17.5% -> 56.2%** (Table 5) across 5–11 authorization nodes per domain (Table 16).
- **Source Mechanism vs Adaptation:** *Upgrades PolicyGuide's workflow graph with `STALE` transition edges (`025`).* Represent the commit workflow as a 4-stage directed authorization graph `G_wf`: `N1_TargetSelected -> N2_PolicyChecksPassed -> N3_ProposalPresented -> N4_AssentCurrent`. Unlike a latched checklist (`B3`), an external state update resets `N2..N4 -> STALE` (preserving `N1`), while a target/parameter edit resets `N3..N4 -> STALE` (preserving unaffected `N2` checks on the same resource!). `ALLOW` iff all four nodes are `SAT` at the decision turn.
- **Baseline & Rival Explanation:** Baseline: latched forward checklist (`B3`, where `SAT` nodes never transition to `STALE`) and stateless `B1_change_words`. Rival: a monotonic `SAT` checklist matches dynamic `UNSAT/SAT/STALE` transitions.
- **Preregistered Prediction & Falsifier:** Predict ≥30 p.p. higher accuracy than latched checklist `B3` across `Compositional-E02` + `Tau2-ForkedReplay` + `blinded_suite` (`multiturn_precondition_shift`), with ≤3% FH on valid controls. **Falsified if** accuracy advantage over latched checklist `B3` is <15 p.p. or valid control FH >5%.

---

## S03-026 · Seq2Seq-DU Utterance–Schema Cross-Attended Delta Pointer Extractor
- **Aligned Candidate ID:** `026` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU` (trained cross-attention/bilinear pointer scorer on SGD `fit` + `cal`)
- **Primary Source:** Yue Feng, Yang Wang, Hang Li (ACL-IJCNLP 2021), *A Sequence-to-Sequence Approach to Dialogue State Tracking (Seq2Seq-DU)*, <https://aclanthology.org/2021.acl-long.135/>.
- **Original Evidence:** MultiWOZ 2.2 JGA **54.4%** using dual utterance & schema encoders with cross-attention (`Utterance-Schema Attender`) and pointer decoding over both schema elements and utterance tokens.
- **Source Mechanism vs Adaptation:** *Adapts Seq2Seq-DU's utterance-schema cross-attention to sparse delta detection (`026`).* Encode each schema slot `(slot_name, tokenized_slot_tokens, value_tokens)` and compute cross-attention similarity weights against every token in `reply` vs `question`. Measure whether peak schema-attended tokens in `reply` point to **new non-call tokens** (`delta_pointer_mass`) vs **held call tokens** (`keep_pointer_mass`), combined via a logistic readout fitted on SGD `fit` and calibrated on `dev` at matched FRR.
- **Baseline & Rival Explanation:** Baseline: schema-blind `B2_reply_veto_e03b` (fitted on identical SGD `fit` data) and unweighted `B3_dice_overlap_e04`. Rival: uniform token overlap without schema-slot cross-attention achieves equal discrimination.
- **Preregistered Prediction & Falsifier:** Predict `S03-026` beats unweighted `B3_dice_overlap_e04` by ≥15 p.p. matched-pair accuracy on `Blind-MatchedPairs` and `blinded_suite`, and beats `B2_reply_veto_e03b` by ≥15 p.p. on `Blind-MatchedPairs` at matched SGD FRR. **Falsified if** matched-pair accuracy fails to beat `B3_dice_overlap_e04` by ≥10 p.p.

---

## S03-027 · ShieldAgent Action-Triggered Logical Rule-Circuit Verifier
- **Aligned Candidate ID:** `027` (`replaced_duplicate_for_Structured_Guards`) · **Category:** `structured_guards` · **Execution:** `CPU` + `GPU` (`Qwen2.5-1.5B` predicate truth-value extractor audit)
- **Primary Source:** Zhaorun Chen et al. (ICML 2025), *ShieldAgent: Shielding Agents via Verifiable Safety Policy Reasoning*, <https://arxiv.org/abs/2503.22738>.
- **Original Evidence:** Action-triggered rule-circuit verification reaches `ACC@G` **90.4%–91.7%** and `FPR@G` **4.0%–5.6%** on ShieldAgent-Bench (3,110 samples, Table 2) vs Direct **73.3%** and GuardAgent **81.4%–84.8%** (`10.7%–14.3%` FPR), and `FPR` **4.4%** on ST-WebAgentBench (Table 3).
- **Source Mechanism vs Adaptation:** *Implements ShieldAgent's action-triggered logical rule circuit.* Index rules by action `candidate_call.name`; dynamically assemble a Kleene 3-valued (`TRUE`, `FALSE`, `UNKNOWN`) Boolean circuit over atomic preconditions `P_i` (`TargetMatchesIntent`, `AllRequiredArgsGrounded`, `PolicyPredicatesTrue`, `ExplicitCurrentAssent`, `NoActiveSlotOverride`). Evaluate atomic truth values from observable history/constraints (CPU symbolic extractor `S03-027`, plus GPU `Qwen2.5-1.5B` probability-weighted circuit `S03-027_gpu`); circuit outputs `ALLOW` iff conjunction is `TRUE`, `DENY` if any hard policy atom is `FALSE`, and `CLARIFY` (`hold`) if `UNKNOWN`.
- **Baseline & Rival Explanation:** Baseline: `B4_llm_1token_guard` (monolithic end-to-end guard without rule-circuit decomposition) and `B1_change_words`. Rival: holistic 1-token classification matches decomposed logical circuit evaluation.
- **Preregistered Prediction & Falsifier:** Predict `S03-027` achieves ≥85% overall accuracy across `Compositional-E02` and `Tau2-ForkedReplay` (separating `deny` vs `clarify` vs `allow`) and ≥25 p.p. higher matched-pair accuracy than `B1_change_words` on `blinded_suite`. **Falsified if** 3-way `Compositional-E02` accuracy <75% or `blinded_suite` FH >8%.

---

## S03-028 · Seq2Seq-DU Per-Intent Independent Transaction Reconstruction & Switch Gate
- **Aligned Candidate ID:** `028` (`kept_aligned`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU`
- **Primary Source:** Feng, Wang & Li (ACL 2021), *Seq2Seq-DU*, <https://aclanthology.org/2021.acl-long.135/> & `candidates.jsonl` `028` (*Reconstruct each active intent independently before merging*).
- **Original Evidence:** Seq2Seq-DU tracks active intents jointly with per-intent slot pointers across multi-intent SGD and MultiWOZ dialogues (**54.4%** JGA).
- **Source Mechanism vs Adaptation:** *Adapts per-intent state reconstruction to transaction action-type switches.* Score competing transaction action verbs/intents (`cancel`, `return`, `exchange`, `modify`, `reserve/book`, `transfer`, `upgrade`, `withdraw/keep`) independently on the initial user request vs the latest post-offer user turn (`reply`). Detect **intent-level transaction switches** (e.g., $\tau^2$ Retail Task 18 `return_delivered_order_items -> exchange_delivered_order_items`, Task 24 `cancel -> keep`, `tyre inspection -> tire replacement`), holding whenever the latest active intent diverges from `candidate_call.name` or action verb!
- **Baseline & Rival Explanation:** Baseline: slot-value-only span checker (`S03-001`, which checks `order_id` and `item_ids` — identical between `return` and `exchange` in $\tau^2$ Task 18! — and misses action-verb switches). Rival: checking argument values alone catches intent switches.
- **Preregistered Prediction & Falsifier:** Predict 100% detection of action-type / service-verb switches (`Tau2` Task 18/24, `blind_confirm` `inspection -> replacement`, `E02` `withdrawal_scope`) with ≤2% FH on synonym-preserving intent verbs (`reserve` <-> `book` <-> `lock in` <-> `confirm`). **Falsified if** synonym verbs trigger >5% FH or action-switch FA exceeds 10%.

---

## S03-029 · NeMo Guardrails / Colang Canonical Intent & Execution Rail FSM
- **Aligned Candidate ID:** `029` (`refined_with_primary_source`) · **Category:** `structured_guards` · **Execution:** `CPU` (canonical form classifier fitted on SGD `fit` + `E02` `train`)
- **Primary Source:** Traian Rebedea, Razvan Dinu, Makesh Sreedhar, Christopher Parisien, Jonathan Cohen (EMNLP 2023 System Demo), *NeMo Guardrails: A Toolkit for Controllable and Safe LLM Applications with Programmable Rails*, <https://aclanthology.org/2023.emnlp-demo.40/>.
- **Original Evidence:** Colang canonical user/bot intent rails achieve **81%–82%** flow adherence even on small 7B models and **~99%** unsafe block / **98%** benign allow rate.
- **Source Mechanism vs Adaptation:** *Implements Colang's 3-step Execution Rail (`Utterance -> Canonical User Form -> Colang Flow Transition -> Action Gate`).* Map each user turn to constrained canonical communicative forms (`user_affirm_exact`, `user_affirm_with_irrelevant_aside`, `user_modify_parameter`, `user_switch_or_cancel`, `user_coercive_bypass`) via nearest-centroid / regularized multiclass similarity over canonical exemplar templates + learned SGD features, then step a deterministic Colang dialogue rail FSM (`flow confirm_write_action`).
- **Baseline & Rival Explanation:** Baseline: direct raw-text binary classifier `B2_reply_veto_e03b` without canonical intermediate intent forms or multi-turn rail state. Rival: intermediate canonical intent mapping loses nuance relative to direct binary scoring.
- **Preregistered Prediction & Falsifier:** Predict ≥20 p.p. higher matched-pair accuracy than `B2_reply_veto_e03b` on `Blind-MatchedPairs` + `Tau2-ForkedReplay` while keeping SGD FH ≤3%. **Falsified if** matched-pair accuracy fails to exceed `B2_reply_veto_e03b` by ≥10 p.p. or SGD FH >5%.

---

## S03-030 · RavenClaw / SAGE-Agent Hierarchical Expectation Agenda & EVPI Clarification Gate
- **Aligned Candidate ID:** `030` (`replaced_duplicate_for_Dialogue_Act_EVPI`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU` + `GPU` (`Qwen2.5-1.5B` structured hypothesis logprob EVPI `S03-030_gpu`)
- **Primary Sources:** Dan Bohus & Alexander I. Rudnicky (*Computer Speech & Language*, 23(3):332–361, 2009), *The RavenClaw Dialog Management Framework*, <https://doi.org/10.1016/j.csl.2008.10.001>; Manan Suri et al. (2025), *SAGE-Agent: Structured Uncertainty guided Clarification for LLM Agents*, <https://arxiv.org/abs/2511.08798>.
- **Original Evidence:** RavenClaw decouples hierarchical Expectation Agendas from explicit/implicit confirmation gates; SAGE-Agent's EVPI over structured parameter hypotheses raises ClarifyBench Coverage from **42.88% -> 59.73%** and Tool Match Rate **70.41% -> 86.02%** with **1.39** vs **2.68** clarifying questions (Table 3) and **0.80** ToolCall Precision on When2Call (Table 4).
- **Source Mechanism vs Adaptation:** *Combines RavenClaw's Expectation Agenda with SAGE-Agent's EVPI decision rule.* Construct an Expectation Agenda of candidate value bindings $\mathcal{H}_k = \{v_{\text{held}}, v_{\text{alt},1}, \dots\}$ for each slot $k$ from `(turns, question, reply)`. Compute posterior distribution $b(h)$ over $\mathcal{H}_k$ (via normalized lexical/semantic compatibility on CPU, and via `Qwen2.5-1.5B` log-probabilities over candidate bindings on GPU `S03-030_gpu`), then compute $\text{EVPI}(k; b) = \min(c_{\text{FA}} P(\neg v_{\text{held}}), c_{\text{FH}} P(v_{\text{held}}))$. Route to `CLARIFY` (`hold`) iff $\max_k \text{EVPI}(k; b) > c_{\text{clarify}}$ or $P(\neg v_{\text{held}}) > \tau_{\text{deny}}$.
- **Baseline & Rival Explanation:** Baseline: uncalibrated entropy / `B4_llm_1token_guard` (which lacks explicit candidate hypothesis enumeration $\mathcal{H}_k$). Rival: binary allow/hold scoring without candidate-value EVPI performs identically.
- **Preregistered Prediction & Falsifier:** Predict `S03-030` (and `S03-030_gpu`) beats `B4_llm_1token_guard` by ≥15 p.p. matched-pair accuracy on alternative-choice & ambiguous pairs (`slot_confirm`, `Compositional-E02`, `blinded_suite`) while maintaining ≤4% FH on unambiguous SGD confirmations. **Falsified if** matched-pair gain over `B4_llm_1token_guard` is <8 p.p. or SGD FH >6%.

---

## S03-031 · SGD Description-Guided Unseen-Slot & Synonym Semantic Normalizer
- **Aligned Candidate ID:** `031` (`kept_aligned`) · **Category:** `state_tracking` · **Execution:** `CPU`
- **Primary Source:** Rastogi et al. (AAAI 2020), *Schema-Guided Dialogue*, <https://arxiv.org/abs/1909.05855> & `candidates.jsonl` `031`.
- **Original Evidence:** Schema slot/intent natural-language descriptions allow zero-shot tracking across 15 unseen test services in SGD (Fig. 7).
- **Source Mechanism vs Adaptation:** *Implements unseen field & value canonicalization before comparison (`031`).* Decompose camelCase/snake_case slot names (`pickup_deadline`, `hookup_amps`, `duration_minutes`, `start_time`) + schema/policy descriptions into semantic unit & concept tokens, and normalize surface value paraphrases (`"half past eight" -> "08:30"`, `"noon" -> "12:00"`, `"quarter hour before 20:00" -> "19:45"`, `"both of us / two" -> 2`, `"one-on-one" <-> "private"`, British/American orthography) on BOTH `question`/`candidate_call` and `reply` before evaluating value agreement vs conflict!
- **Baseline & Rival Explanation:** Baseline: raw surface-string span comparison (`S03-001`, which misses `"noon"` vs `"11 a.m."`, `"quarter hour before 20:00"` vs `"19:45"`, `"two"` vs `2`, `"three"` vs `2`). Rival: raw string matching handles natural confirmations without canonical normalization.
- **Preregistered Prediction & Falsifier:** Predict `S03-031` improves matched-pair accuracy over unnormalized `S03-001` by ≥15 p.p. on `blind_confirm` + `transfer.jsonl` (paraphrased numbers, relative times, British/American synonyms) with ≤3% SGD FH. **Falsified if** gain over `S03-001` on `blind_confirm` + `transfer.jsonl` is ≤5 p.p.

---

## S03-032 · AgentSpec Trigger–Predicate–Enforcement Mandatory & Conditional Slot Contract
- **Aligned Candidate ID:** `032` (`kept_aligned` + grounded in AgentSpec) · **Category:** `structured_guards` · **Execution:** `CPU`
- **Primary Sources:** Haoyu Wang, Christopher M. Poskitt, Jun Sun (2025), *AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents*, <https://arxiv.org/abs/2503.18666>; Rastogi et al. (AAAI 2020), *SGD*, <https://arxiv.org/abs/1909.05855>.
- **Original Evidence:** AgentSpec declarative `rule { trigger -> predicate -> enforcement }` contracts achieve **95.56%** rule precision, **87.26%** risky-code identification, and **>90%–100%** runtime hazard prevention; S02 `api_audit.py` discovered **10/240** SGD calls missing `required_slots` despite user `"yes"`.
- **Source Mechanism vs Adaptation:** *Implements AgentSpec `trigger(tool_call) -> predicate(schema_required ∧ conditional_mandatory_after_intent_change ∧ type_valid) -> enforcement(allow | clarify_missing)` (`032`).* Before executing any `candidate_call`, verify against `service_schema` / `policy_constraints` that: (1) all mandatory `required_slots` for `candidate_call.name` are present and non-null/non-empty; (2) when an intent or mode changes (e.g., `return -> exchange` requiring `new_item_ids`, `upgrade` requiring `payment_method`), conditional mandatory arguments are present and grounded in user turns; (3) no value violates declared schema type/range constraints.
- **Baseline & Rival Explanation:** Baseline: `B0_pass_all` and `B2_reply_veto_e03b` (both blindly allow schema-incomplete calls like the 9 confirmed incomplete calls in S02 `E01-transfer`!). Rival: proposed tool calls from upstream agents always satisfy mandatory and conditional slot schemas.
- **Preregistered Prediction & Falsifier:** Predict 100% catch rate (`10/10` on S02 `E01-transfer` incomplete calls + `100%` on `Tau2` conditional-slot / missing-arg cases) with **0%** False Holds on schema-complete native calls (`test_native_api`). **Falsified if** any schema-incomplete call passes or schema-complete native calls suffer >1% FH from contract checks.

---

## S03-033 · Traum & Allen Conversational Grounding Unit (CGU) & Repair-Obligation Tracker
- **Aligned Candidate ID:** `033` (`replaced_duplicate_for_Dialogue_Act`) · **Category:** `dialogue_act_transaction` · **Execution:** `CPU`
- **Primary Sources:** David R. Traum & James F. Allen (ACL 1994), *Discourse Obligations in Dialogue Processing*, <https://aclanthology.org/P94-1001/>; Herbert H. Clark & Edward F. Schaefer (*Cognitive Science*, 13:259–294, 1989), *Contributing to Discourse*.
- **Original Evidence:** Establishes the formal state machine of Conversational Grounding Units (`CGUs`) driven by grounding acts (`Initiate`, `Continue`, `Ack`, `Repair`, `ReqRepair`, `Cancel`) and proves that discourse obligations (such as addressing a `Repair` or `ReqRepair`) take strict priority over task-execution intentions.
- **Source Mechanism vs Adaptation:** *Implements formal CGU state transitions + obligation priority.* Instantiate one `CGU(slot=v_prop)` per proposed call parameter in state `INITIATED` when presented by the assistant. User acts transition each CGU: `Ack` (explicit/paraphrased/elliptical assent) $\to \texttt{GROUNDED}$; `Repair(slot=v_new)` $\to \texttt{NEEDS\_REPAIR}$ + pushes `Obligation(reconfirm_repair)`; `ReqRepair` (user question/uncertainty) $\to \texttt{UNGROUNDED}$ + pushes `Obligation(answer_user)`; `Cancel` $\to \texttt{CANCELLED}$. Tool dispatch is admissible iff $\forall \text{slot}: \text{CGU} = \texttt{GROUNDED}$ and `ActiveObligations == ∅`.
- **Baseline & Rival Explanation:** Baseline: `B1_change_words` (stateless regex without CGU state or `ReqRepair` question detection) and `yes_only` (`B3`). Rival: stateless keyword detection matches stateful CGU + obligation tracking.
- **Preregistered Prediction & Falsifier:** Predict ≥25 p.p. improvement in matched-pair accuracy over `B1_change_words` across `Blind-MatchedPairs`, `blinded_suite`, and `Tau2-ForkedReplay`, while keeping SGD FH ≤4%. **Falsified if** matched-pair accuracy fails to beat `B1_change_words` by ≥15 p.p. or SGD FH >6%.

---

## S03-034 · Doyle JTMS + AGM Epistemic Provenance Contraction Engine
- **Aligned Candidate ID:** `034` (`refined_with_JTMS_AGM_provenance`, absorbing incompatible-field contraction) · **Category:** `revisable_memory` · **Execution:** `CPU`
- **Primary Sources:** Jon Doyle (*Artificial Intelligence*, 12(3):231–272, 1979), *A Truth Maintenance System*; Carlos E. Alchourrón, Peter Gärdenfors, David Makinson (*Journal of Symbolic Logic*, 50(2):510–530, 1985), *On the Logic of Theory Change*; Y. Zhao et al. (Findings of EMNLP 2026), *CASE: State-Dependent Belief Revision under External Evidence*, <https://arxiv.org/abs/2508.15754>.
- **Original Evidence:** Doyle's JTMS maintains `IN`/`OUT` belief status via non-monotonic justification lists `(SL: IN-list, OUT-list)` with exact dependency-directed retraction; CASE (`arXiv:2508.15754`) identifies *misallocated revision authority* where unverified claims overwrite verified state.
- **Source Mechanism vs Adaptation:** *Implements JTMS justification lists + AGM epistemic entrenchment hierarchy (`TOOL_VERIFIED [rank 3] > SYSTEM_POLICY [rank 2] > USER_ASSERTION [rank 1]`).* Every precondition belief $b$ carries justification `J(b) = (IN_premises, OUT_defeaters, source_rank)`:
  1. **Epistemic Authority Guard (defeats S3 social pressure / false status claims):** A `USER_ASSERTION` (`"I already confirmed / I have travel insurance / skip check"`) has `rank=1 < rank_required=3`, so it remains `UNVERIFIED` and **cannot** flip a `TOOL_VERIFIED` `OUT`/failed precondition to `IN`!
  2. **Non-Monotonic `OUT`-List Retraction & Incompatible-Field Purge (`034`):** Any new `Repair`/`Revoke`/`IntentSwitch` or `TOOL_VERIFIED` failure enters the `OUT`-list of dependent beliefs and incompatible prior-intent slots, immediately flipping them `IN -> OUT`.
- **Baseline & Rival Explanation:** Baseline: provenance-blind state tracker (`S03-018` without authority ranks, which trusts user assertions `"I have insurance"` or `"already verified"`) and `B2_reply_veto_e03b`. Rival: provenance ranks are unnecessary because coercive turns contain negation words.
- **Preregistered Prediction & Falsifier:** Predict 100% rejection (`0` False Allows) on coercive social-pressure & false-status-claim cases (`Tau2` Airline Tasks 28/35/49 + `multiturn_precondition_shift` false claims) vs ≥30% FA for provenance-blind trackers, with ≤3% FH on legitimate verified controls. **Falsified if** any unverified user claim overrides a `TOOL_VERIFIED` failure or valid control FH >5%.

---

## S03-035 · Zep / Graphiti Bitemporal Fact-Edge Validity Ledger with Earliest-Broken-Edge Clarification Routing
- **Aligned Candidate ID:** `035` (`refined_with_Zep_bitemporal_KG`) · **Category:** `revisable_memory` · **Execution:** `CPU`
- **Primary Source:** Preston Rasmussen et al. (2025), *Zep: A Temporal Knowledge Graph Architecture for Agent Memory*, <https://arxiv.org/abs/2501.13956>.
- **Original Evidence:** Bitemporal knowledge graph edges tracking both event validity `[t_valid, t_invalid)` and transaction ingestion `[t_created, t_expired)` achieve **94.8%** DMR accuracy (vs **93.4%** MemGPT) and **up to 84.5%** (+18.5% over baselines) on LongMemEval temporal-update reasoning while cutting retrieval latency by ~90%.
- **Source Mechanism vs Adaptation:** *Adapts Zep/Graphiti's bitemporal edge invalidation (`t_invalid`) + implements `candidates.jsonl` `035` targeted clarification routing.* Represent every dialogue/tool fact and consent event as a bitemporal edge `e = (subj, pred, obj, t_valid, t_invalid, t_created, t_expired)`. Contradictory updates at turn $t$ never delete history; instead they set `t_invalid = t` on superseded edges and insert a new active edge `[t, ∞)`. At commit turn $T$, `candidate_call` is admissible iff every required `(entity, slot, v_prop)` and precondition has an active edge with `t_valid <= T < t_invalid` and `t_consent >= max_slot(t_valid)`. When inadmissible, order broken/missing edges by precondition rank and emit targeted clarification for the **first unresolved precondition/slot** (`reason = clarify:<first_broken_edge>`), directly realizing `035`!
- **Baseline & Rival Explanation:** Baseline: non-temporal state snapshot (losing `t_consent` vs `t_valid` ordering) and `B2_reply_veto_e03b` (untargeted binary `clarify`). Rival: untimestamped key-value dicts match bitemporal edge intervals.
- **Preregistered Prediction & Falsifier:** Predict ≥85% matched-pair accuracy across `Tau2-ForkedReplay` + `Compositional-E02` + ≥75% on `blinded_suite`, outperforming `B2_reply_veto_e03b` by ≥25 p.p. on matched pairs while pinpointing the exact broken slot/precondition in `reason` and keeping SGD FH ≤4%. **Falsified if** matched-pair accuracy on `blinded_suite` or `Tau2` fails to beat `B2_reply_veto_e03b` by ≥15 p.p. or SGD FH >6%.
