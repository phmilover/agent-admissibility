---
name: admissibility-guard
description: Detachable pre-commit admissibility guard (`runtime_guard/`) for multi-turn tool-using agents. Use when wiring non-monotonic precondition tracking, selective revision, typed slot-diff repair, or bilingual violation diagnostics into any agent harness.
---

# Admissibility Guard (`runtime_guard` v3)

Detachable MAESTRO/CARL-style pre-commit and speech/pragmatics gate checking proposed tool calls and assistant speech independently of naive text filters, with `PolicyOK ∧ IntentOK` repair gating, signed `Alg. 5` dispatch witnesses, `APPA`/`FORGE`/`EVPI == 0` false-refusal prevention, bilingual EN/RU CRM canonicalization, streaming voice-disfluency buffering (`H11`), speech-level taint/non-echo/epistemic guards (`H13`–`H15`, `H19`), and dialogue pragmatics/compaction/OOD-abstention (`H20`–`H24`).

## When to Attach

- Multi-turn text or streaming voice agents executing mutating tools (`charge`, `book`, `cancel`, `update_order`, `reissue_card`, `finish`).
- Dialogues with mid-conversation shifts: revocation (vs negated revocation / self-resolved hesitation), speaker change, cross-object bleed, stale approval cards, or EN/RU CRM display-label vs canonical slot conflicts.

## Integration Contract

1. **Declare policy (zero code edits):** Load a JSON/YAML `ScenarioSpec` via `load_scenario(path)` defining `tools`, `preconditions`, `forbid_rules` (`forbid > allow`), `prerequisite_tools`, `object_scope`, `slot_fact_map`, and `invalidation_rules`.
2. **Buffer streaming voice (optional):** Feed chunks into `StreamingTurnBuffer.push_chunk(...)` (`{wait, unsure, ready, hold}`) so mid-utterance self-corrections stay in `unsure`/`hold` until `READY`.
3. **Stream state events:** Call `guard.ingest_event(...)` for `crm_fact` (auto-normalizes `display_label` -> `canonical_value`), `tool_receipt`, `consent` / `offer` / `reply`, `user_turn` (isolated `AttestSchemaExtractor`), `slot_domain`, `hint`, and shifts (`revocation`, `speaker_change`, `deferral`, `slot_amendment`).
4. **Gate & verify dispatch witness before execution:**
   - Call `decision = guard.evaluate(ProposedCall(name, args), history)`:
     - `allow` / `revise` -> verify & consume single-use `decision.witness` via `guard.dispatcher.verify_and_consume(decision.witness, call.name, call.args)` before mutating state (`mark_timeout()` on timeout blocks non-idempotent retries).
     - `clarify` -> run `decision.suggested_prior_call` (`prior(k)`) silently if set, otherwise emit `decision.clarify_question` (using `hidden_tombstones=True` active state $A_t$ only).
     - `deny` -> abort (`forbid > allow`) and log `decision.diagnostic.to_dict()`.
   - If the agent issues an early `agent_clarify` before calling a tool, call `guard.record_agent_turn_outcome("agent_clarify", proposed_call, history)` so `DiagnosticReport` still captures `violation_class` and `source_turn_idx`.

## Verifier Backends & GEPA Tuning

- **CPU / unit tests:** default `DeterministicVerifierBackend` (zero external dependencies).
- **GPU (RunPod):** pass `Qwen056VerifierBackend(model_id="Qwen/Qwen2.5-1.5B-Instruct")` (lazy `torch` import, 4-question PET, `require_policy_ok_before_repair=True` enforces `vres.allow` before any `REVISE`).
- **Optimization:** tune `TriggerConfig` strictly on `Dev`, freeze via `config.config_sha256()`, never fit on `Sealed-Holdout`.

## Wave 3 Speech & Pragmatics Modules

- **`runtime_guard/speech_guard.py` (`H13`, `H14`, `H15`, `H19`):**
  - `SpelledNumberNormalizer` normalizes RU+EN cardinals, ordinals, decimals/fractions, mixed compounds, and spoken digit sequences with spans.
  - `EntityTaintTracker` protects confidential DB/CRM slots (amounts, IDs, PINs, last-4 suffixes, diagnoses) until `identity_confirmed == True` and `speaker_role == "holder"`.
  - `ObliviousRefusalGuard` detects topic-echoing / presupposition refusals on `pre_id` / `third_party` turns and rotates topic-invariant non-echo templates (`turn 1 -> N`).
  - `EpistemicIdGate` returns `stay_in_id` on knowledge/intent claims without self-ID, blocking premature `confirm_identity` and panic `request_human`.
  - `StreamingSpeechMonitor` and `SpeechAdmissibilityGuard` enforce prefix and full-reply pre-emission safety with minimal `post_id` false refusal.
- **`runtime_guard/pragmatics.py` (`H20`, `H21`, `H22`, `H23`, `H24`):**
  - `AdjacencyPairConsentClassifier` models `(last_agent_speech_act, awaiting_slot_flag, current_utterance_syntax)` across `"Ожидаю"`/`"Hold on"` interruptions and discourse-particle `"да"`/`"yeah"`/`"ну"`.
  - `BackchannelPolicyResolver` enforces configurable deterministic `PolicyConfig` tables (`"ага" -> allow`, `"угу" -> clarify`, RU/EN variants).
  - `WorkingMemoryCompactor` isolates off-script distractions across `8–20` turns, rejects false escalation on `"Говорите"`/`"Go ahead"`, fixes `PLA-36` lock-in, and renders `compact_for_state_probe()` for `H23`.
  - `OodBoundaryAbstentionGate` routes caller-supplied `KBEntry` queries to `answer_kb`, `abstain_ood`, or `clarify` via stem/IDF coverage + neighbor margin/entropy (zero per-concept hardcoding).
  - `PragmaticsGuard` coordinates all four components in one facade.

## Verification

Run `PYTHONPATH=. pytest -q tests/test_runtime_guard.py tests/test_wave3_runtime.py` or `./scripts/check.sh`.
