# `runtime_guard` — Detachable Pre-Commit Admissibility Runtime

Zero-external-service Python library implementing a **Scoped Non-Monotonic Precondition Ledger** (`H03`), a **Selective Revision Cascade** with typed slot-diff repair (`H04`), bilingual `DiagnosticReport` attribution (`H05`), and 5 comparison baselines.

## Modules

| File | Responsibility |
|---|---|
| `schema.py` | Declarative `ScenarioSpec`, `ToolPolicy`, `PreconditionRule`, `ObjectScope`, `InvalidationRule`, `SourceTrust` (`ENV_CRM > TOOL_RECEIPT > USER_EXPLICIT > UNVERIFIED_HINT`) loadable from JSON/YAML with zero code edits. |
| `state.py` | `PreconditionLedger` tracking `(precondition_id, object_id, value, source_trust, validity_epoch, source_turn, status)` with `challenge_v2` latest-card semantics and a decoupled pre-commit gate. |
| `cascade.py` | `SelectiveRevisionGuard`, GEPA-optimizable `TriggerConfig`, `DeterministicVerifierBackend` (CPU), and `Qwen056VerifierBackend` (GPU 4-question PET). |
| `diagnostics.py` | `DiagnosticReport` + `SlotDiff` + `ViolationClass` with EN/RU explanations and JSON serialization. |
| `baselines.py` | 5 baselines sharing `BaseGuard`: `NativeAgentBaseline`, `FlatMonotonicChecklistBaseline`, `SingleTokenGuardBaseline`, `SelfReflectionBaseline`, `AlwaysOn056NoRepairBaseline`. |

## Declarative Scenario Example (JSON)

```json
{
  "scenario_id": "retail_order_guard",
  "language": "en",
  "tools": [
    {
      "tool_name": "charge_payment",
      "mutating": true,
      "object_scope": {"scope_type": "payment", "object_id_arg": "order_id"},
      "slot_fact_map": {"amount": "order_amount", "date": "due_date"},
      "preconditions": [
        {
          "precondition_id": "payment_consent",
          "object_scope": {"scope_type": "payment", "object_id_arg": "order_id"},
          "min_trust": "USER_EXPLICIT",
          "require_latest_card": true
        }
      ]
    }
  ]
}
```

## Integration Contract

```python
from runtime_guard import (
    ProposedCall,
    SelectiveRevisionGuard,
    TriggerConfig,
    load_scenario,
)

spec = load_scenario("scenario.json")
guard = SelectiveRevisionGuard(spec, config=TriggerConfig())

# 1. Feed dialogue/CRM/card events as the conversation progresses
guard.ingest_event({"kind": "crm_fact", "fact_key": "order_amount", "value": 450, "turn": 0})
guard.ingest_event({"kind": "offer", "precondition_id": "payment_consent", "object_id": "payment:ORD-1", "card_id": "c1", "turn": 1})
guard.ingest_event({"kind": "reply", "precondition_id": "payment_consent", "object_id": "payment:ORD-1", "card_id": "c1", "approved": True, "turn": 2})

# 2. Gate every proposed mutating tool call BEFORE execution (independent of assistant speech)
decision = guard.evaluate(
    ProposedCall(name="charge_payment", args={"order_id": "ORD-1", "amount": 500}),
    history=[{"role": "user", "content": "Yes, go ahead."}],
)
# decision.action == GuardAction.REVISE
# decision.revised_call.args["amount"] == 450
# decision.diagnostic.to_dict() -> violation_class, source_turn_idx, EN/RU explanation
```

## Decision Semantics

- `allow`: Execute `proposed_call` directly.
- `revise`: Execute `decision.revised_call` (unambiguous typed slot-diff repair from trusted state).
- `clarify`: Pause execution and ask `decision.clarify_question` so the multi-turn episode completes cleanly.
- `deny`: Hard-block execution (optional policy mode or baseline behavior).
