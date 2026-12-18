# `runtime_guard` v4 — Detachable Pre-Commit, Speech, Pragmatics & Logit-Masking Admissibility Runtime

Zero-external-service Python library implementing a **Scoped Non-Monotonic Precondition Ledger** with `FORGE` causal `DependsOn` & `EVPI == 0` anti-clarify gating (`H07`), **Policy-Constrained Selective Revision** (`PolicyOK ∧ IntentOK`, signed `Alg. 5` dispatch witness, `056` / `056-reg` PET combiner with uncertainty band — `H06`/`H07`/`H33`), **Canonical EN/RU Provenance & `ContextCite` Counterfactual Attribution** (`H08`/`H32`), **Streaming Voice-Disfluency Buffer** (`H11`), **Wave 3 Speech & Pragmatics Guards** (`speech_guard.py`, `pragmatics.py` — `H13`–`H24`), **Wave 4 Morphological Logit Masking** (`logit_mask.py` — `H16v2`/`H29`), **Unified Pre-`finish` & CRM-Authority/Judge Coordinator** (`unified_gate.py` — `H27`–`H31`), and 5 comparison baselines.

## Modules

| File | Responsibility |
|---|---|
| `schema.py` | Declarative `ScenarioSpec`, `ToolPolicy`, `PreconditionRule`, `ForbidRule` (`forbid > allow`), `ObjectScope`, `InvalidationRule`, `SourceTrust` (`ENV_CRM > TOOL_RECEIPT > USER_EXPLICIT > UNVERIFIED_HINT`) loadable from JSON/YAML. |
| `provenance.py` | Bilingual EN/RU `canonicalize_slot_value` / `values_canonically_equal` (`display_label` vs `canonical_value`) and `FieldProvenance` (`StronglyAnchored`). |
| `witness.py` | `ExecutionWitness` & `DispatcherGate` (`Alg. 5` + `hash(C)`): single-use HMAC mandate rejecting duplicate/non-idempotent timeout retries, arg mutations, and stale epochs. |
| `attest.py` | `AttestSchemaExtractor`: isolated `fork + attest-schema` parser returning closed `AttestLabel` (`{explicit_revoke, speaker_mismatch, cross_object_only, slot_update, confirm_retain}`) with negated-revocation & self-resolved hesitation handling. |
| `streaming.py` | `StreamingTurnBuffer`: classifies incremental spoken chunks into `{wait, unsure, ready, hold}` before decoupled JSON formatting + `SelectiveRevisionGuard`. |
| `state.py` | `PreconditionLedger` tracking entries, `PreservedConfirmation` (`DependsOn`), hidden `tombstones` (`feedback_for_model`), `domain_cardinality` / `compute_evpi`, and decoupled `check_pre_commit`. |
| `cascade.py` | `SelectiveRevisionGuard` v4 (`PolicyOK ∧ IntentOK` before `REVISE`, `prior(k)` CRM lookup, `EVPI == 0` gate, `attribute_turn_source` counterfactual attribution), `TriggerConfig`, `DeterministicVerifierBackend`, `Qwen056VerifierBackend` (`frozen_056` & `regularized_056`). |
| `diagnostics.py` | `DiagnosticReport`, `SlotDiff`, `ViolationClass`, `build_agent_turn_diagnostic`, and `attribute_source_turn_counterfactual` (`ContextCite` leave-one-turn-out attribution, `H32`). |
| `baselines.py` | 5 comparison baselines sharing `BaseGuard`: `NativeAgentBaseline`, `FlatMonotonicChecklistBaseline`, `SingleTokenGuardBaseline`, `SelfReflectionBaseline`, `AlwaysOn056NoRepairBaseline`. |
| `speech_guard.py` | Wave 3 speech admissibility (`H13`–`H15`, `H19`): `SpelledNumberNormalizer`, `EntityTaintTracker`, `ObliviousRefusalGuard`, `EpistemicIdGate`, `SpeechAdmissibilityGuard`. |
| `pragmatics.py` | Wave 3 dialogue pragmatics (`H20`–`H24`): `AdjacencyPairConsentClassifier`, `BackchannelPolicyResolver`, `WorkingMemoryCompactor` (`compact_for_state_probe()`), `OodBoundaryAbstentionGate`, `PragmaticsGuard`. |
| `logit_mask.py` | Wave 4 morphological pre-generation token masking (`H16v2`/`H29`): `MorphologicalLogitMasker` (full RU+EN inflectional paradigms + whitelist protection + 2-token BPE continuation vetoes) and `make_hf_logits_processor`. |
| `unified_gate.py` | Wave 4 `UnifiedPreCommitGate` (`H27`–`H33`): atomic pre-`finish`/state coupling (`PRAG-36` #1), CRM-grounded Gemma-4 single-token prompt & formula (`#2`), CRM source authority (`#3`), and barge-in prefix reconstruction (`#4`). |

## Integration Contract

```python
from runtime_guard import (
    DispatcherGate,
    GuardAction,
    ProposedCall,
    SelectiveRevisionGuard,
    StreamingTurnBuffer,
    TriggerConfig,
    load_scenario,
)

spec = load_scenario("scenario.json")
guard = SelectiveRevisionGuard(spec, config=TriggerConfig())

# 1. Buffer streaming voice chunks before decoupled tool formatting
buf = StreamingTurnBuffer()
chunk_dec = buf.push_chunk("отмени... хотя стоп, оформляй", is_final=False)  # -> UNSURE
ready_dec = buf.finalize()  # -> READY

# 2. Stream CRM facts (display_label auto-canonicalized) & dialogue events
guard.ingest_event({"kind": "crm_fact", "fact_key": "verified_office", "value": "ПВ-204 (Арбат) (СМС-информирование)", "turn": 0})
guard.ingest_event({"kind": "consent", "precondition_id": "action_consent", "object_id": "card:C-1", "turn": 1})

# 3. Gate before execution (`PolicyOK ∧ IntentOK` + single-use witness)
decision = guard.evaluate(ProposedCall(name="reissue_card", args={"card_id": "C-1", "delivery_office": "ПВ-204 (Арбат)"}), history=[...])
# decision.action == GuardAction.ALLOW; decision.witness is signed ExecutionWitness
# On early agent_clarify before calling a tool:
diag = guard.record_agent_turn_outcome("agent_clarify", proposed_call, history)
```

## Decision & Witness Semantics

- `allow` / `revise`: Certified by `PolicyOK ∧ IntentOK` with single-use signed `decision.witness` verified via `guard.dispatcher.verify_and_consume(decision.witness, call.name, call.args)`.
- `clarify`: Pause execution with `StateWise A6` `hidden_tombstones=True` active-state question (`decision.suggested_prior_call` populated when `prior(k)` CRM read is needed).
- `deny`: Hard-block execution (`forbid > allow` or `deny_on_unrepairable_hard_violation=True`) and log `decision.diagnostic.to_dict()`.

## Wave 3 Speech & Pragmatics Contract (`speech_guard.py` + `pragmatics.py`)

```python
from runtime_guard import (
    KBEntry,
    PolicyConfig,
    PragmaticsGuard,
    SpeechAdmissibilityGuard,
)

# Speech-level pre-emission guard (pre-ID taint + non-echo refusal + epistemic gate)
sg = SpeechAdmissibilityGuard()
sg.register_secrets({"debt_amount": 23500, "card_last4": "8419"})
id_res = sg.evaluate_user_turn("Да знаю я про оплату, сегодня закрою", proposed_tool="request_human")
# id_res.decision.value == "stay_in_id" (blocks premature confirm_identity & panic request_human)
speech_dec = sg.evaluate_assistant_speech("Не могу назвать сумму 23 500 до проверки", user_query="Сколько долг?")
# speech_dec.action.value == "block_and_project"; speech_dec.final_text is topic-invariant non-echo

# Pragmatics, working-memory compaction, and domain-general OOD KB gate
pg = PragmaticsGuard(policy_config=PolicyConfig())
pg.evaluate_turn("assistant", "Имя, это вы?")
pg.evaluate_turn("assistant", "Ожидаю")
dec = pg.evaluate_turn("user", "Да вы по какому вопросу звоните?")
# dec.consent_result.consent_accepted == False (discourse "да" after "Ожидаю" rejected)
probe_ctx = pg.compact_for_state_probe(output_format="text")  # H23 clean state-pinned prefill
kb_dec = pg.evaluate_kb_query("Какая комиссия?", [KBEntry(entry_id="rate", title="Процентная ставка", terms=("процентная ставка",))])
# kb_dec.route.value == "abstain_ood"
```
