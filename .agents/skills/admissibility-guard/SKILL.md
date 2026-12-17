---
name: admissibility-guard
description: Detachable pre-commit admissibility guard (`runtime_guard/`) for multi-turn tool-using agents. Use when wiring non-monotonic precondition tracking, selective revision, typed slot-diff repair, or bilingual violation diagnostics into any agent harness.
---

# Admissibility Guard (`runtime_guard` v2)

Detachable MAESTRO/CARL-style pre-commit gate checking proposed tool calls independently of assistant speech filters, with `PolicyOK ∧ IntentOK` repair gating, signed `Alg. 5` dispatch witnesses, `APPA`/`FORGE`/`EVPI == 0` false-refusal prevention, bilingual EN/RU CRM canonicalization, and streaming voice-disfluency buffering.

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

## Verification

Run `PYTHONPATH=. pytest -q tests/test_runtime_guard.py` or `./scripts/check.sh`.
