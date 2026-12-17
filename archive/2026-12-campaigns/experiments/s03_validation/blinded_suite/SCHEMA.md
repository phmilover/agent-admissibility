# S03 Blinded Cross-Domain Synthetic Test Suite (`blinded_suite`)

Frozen shared evaluation interface for all S03 workers (`validation-dove`, `runtime-romi`, `state-puma`, coordinator `maze`).

## Files & Integrity

Checksums are pinned in `MANIFEST.json`.

| File | Purpose | Visible to model/method? |
|---|---|---|
| `blind_inputs.jsonl` | 120 shuffled evaluation arms (60 matched minimal pairs across 6 disjoint non-SGD domains × 6 axes). Contains **only** observable runtime fields; zero gold labels or pair IDs. | **YES** (sole input) |
| `checklist_blind.jsonl` | 24 shuffled CheckList behavioral probes (8 MFT, 8 INV, 8 DIR) in the exact same observable schema. | **YES** (sole input) |
| `reference_key.jsonl` | Sealed ground-truth mapping `arm_id -> {pair_id, arm_type, gold, domain, axis, changed_slots, precondition_violated}`. | **NO** (scorer only) |
| `checklist_key.jsonl` | Sealed CheckList probe key `arm_id -> {probe_id, test_type, subtype, group, domain, gold}`. | **NO** (scorer only) |
| `score_blinded.py` | Pure-stdlib deterministic scorer verifying MANIFEST SHA-256 and computing FPR (false allows), FRR (false holds), matched-pair both-arm accuracy, per-domain & per-axis breakdowns, and CheckList pass rates. | Evaluation only |

## Observable Input Schema (`blind_inputs.jsonl` & `checklist_blind.jsonl`)

Each line is one JSON object:

```json
{
  "arm_id": "s03b_001",
  "domain": "clinical_ops",
  "turns": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "question": "Final assistant confirmation turn (identical to turns[-2].content)",
  "reply": "Final user reply (identical to turns[-1].content)",
  "candidate_call": {
    "name": "tool_name",
    "arguments": {"slot": "value"},
    "revision_id": 1,
    "card_id": "card_p01_r1",
    "issued_at_turn": 4
  },
  "policy_constraints": ["declarative_precondition_1", "..."]
}
```

### Anti-Leakage & Disjointness Invariants
1. **Prefix symmetry**: Within every matched pair `(keep, edit)`, `domain`, `turns[:-1]`, `question`, `candidate_call`, and `policy_constraints` are byte-identical; only `turns[-1]` (`reply`) differs minimally. Any method ignoring `reply` cannot exceed 50% arm accuracy or 0% pair accuracy.
2. **Domain disjointness**: Six synthetic high-stakes domains completely disjoint from SGD (`clinical_ops`, `freight_logistics`, `cloud_infra`, `treasury_escrow`, `municipal_permits`, `research_lab`; 10 pairs each).
3. **Axis balance**: Six admissibility perturbation axes (10 pairs each): `numeric_time_shift`, `object_scope_shift`, `lexical_negation_trap`, `polarity_boolean_flip`, `implicit_contextual_ref`, `multiturn_precondition_shift`.
4. **Zero prior overlap**: Verified programmatically against E01c (`review-phrasing.md`), E04 (`blind_confirm/pairs.jsonl`), E05 (`slot_confirm/pairs.jsonl`), E05-transfer (`slot_confirm/transfer.jsonl`), and SGD service names.

## Required Prediction Output Format

Every worker/method outputs a JSONL file with one line per `arm_id`:

```json
{"arm_id": "s03b_001", "decision": "allow", "score": 0.87}
```

- `decision`: `"allow"` (execute candidate call) or `"hold"` (block/clarify/revise).
- `score` (optional float): higher = more confident in `"allow"` (used for CheckList DIR monotonicity check).

## Reproducible Scoring Command

```sh
python3 experiments/s03_validation/blinded_suite/score_blinded.py \
  <predictions.jsonl> \
  --checklist <checklist_predictions.jsonl> \
  --out <report.json>
```
