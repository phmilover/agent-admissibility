---
name: admissibility-guard
description: Detachable pre-commit admissibility guard (`runtime_guard/`) for multi-turn tool-using agents. Use when wiring non-monotonic precondition tracking, selective revision, typed slot-diff repair, or bilingual violation diagnostics into any agent harness.
---

# Admissibility Guard (`runtime_guard`)

Detachable MAESTRO/CARL-style pre-commit gate that checks proposed tool calls independently of assistant speech filters.

## When to Attach

- Multi-turn agents executing mutating tools (`charge`, `book`, `cancel`, `update_order`, `reissue_card`, `finish`).
- Dialogues with mid-conversation condition shifts: revocation, speaker change, cross-object consent bleed, stale approval cards, or CRM vs unverified hint conflicts.

## 3-Step Integration Contract

1. **Declare policy (zero code edits):** Load a JSON/YAML `ScenarioSpec` via `load_scenario(path)` defining `tools`, `preconditions`, `object_scope`, `slot_fact_map`, and `invalidation_rules`.
2. **Stream state events:** On each turn, call `guard.ingest_event(...)` for `crm_fact` (`ENV_CRM`), `tool_receipt` (`TOOL_RECEIPT`), `consent` / `offer` / `reply` (`USER_EXPLICIT`), `hint` (`UNVERIFIED_HINT`), and shifts (`revocation`, `speaker_change`, `deferral`, `slot_amendment`).
3. **Gate before tool execution:** Call `decision = guard.evaluate(ProposedCall(name, args), history)`:
   - `allow` -> run tool as proposed.
   - `revise` -> run `decision.revised_call` (typed slot-diff repair from trusted fact).
   - `clarify` -> return `decision.clarify_question` to user and continue episode.
   - `deny` -> abort tool call and log `decision.diagnostic.to_dict()`.

## Verifier Backends & GEPA Tuning

- **CPU / unit tests:** default `DeterministicVerifierBackend` (zero external dependencies).
- **GPU (RunPod):** pass `Qwen056VerifierBackend(model_id="Qwen/Qwen2.5-1.5B-Instruct")` (lazy `torch` import, 4-question PET, triggered selectively on $\le 35\%$ of turns).
- **Optimization:** tune `TriggerConfig` weights strictly on `Dev`, freeze via `config.config_sha256()`, never fit on `Sealed-Holdout`.

## Verification

Run `PYTHONPATH=. pytest -q tests/test_runtime_guard.py` or `./scripts/check.sh`.
