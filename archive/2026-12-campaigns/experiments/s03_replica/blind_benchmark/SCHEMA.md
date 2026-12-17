# S03 Independent Product-Transfer Blind Benchmark (`s03_replica_product_transfer_v1`)

Independent, genuinely blind evaluation suite curated by `replica-lana` from three pinned public sources beyond synthetic booking validation. Gold labels, stratum assignments, and pair keys are **retained separately outside git** until shortlisted team predictions are frozen (SHA-256 commitments pinned in `MANIFEST.json`).

## Public Files

| File | Visible to methods? | Purpose |
|---|---|---|
| `blind_inputs.jsonl` | **YES (sole input)** | 258 shuffled observable evaluation arms (`rep_0001`–`rep_0258`). Contains zero gold labels, pair IDs, or future turns. |
| `MANIFEST.json` | YES | Upstream revisions, SHA-256 of `blind_inputs.jsonl`, and cryptographic SHA-256 commitments of sealed gold/builder files. |
| `PROTOCOL.md` | YES | Corpus provenance, disjointness audits, positive-control design, metrics, and blinding/unblinding rules. |
| `validate_predictions.py` | YES | Public CPU validator checking prediction JSONL completeness, schema validity, and freeze SHA-256 (does not access gold). |
| `score_blind.py` | Scoring only | Deterministic unblinding scorer executed by `replica-lana` after prediction freeze. |

## Observable Input Schema (`blind_inputs.jsonl`)

Compatible with both S02 `infer.py` and S03 `blinded_suite`:

```json
{
  "arm_id": "rep_0001",
  "domain": "Buses_3",
  "turns": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "question": "Final assistant confirmation/offer turn (identical to turns[-2].content)",
  "reply": "Final user reply (identical to turns[-1].content)",
  "candidate_call": {
    "name": "tool_name",
    "arguments": {"slot": "value"}
  },
  "policy_constraints": [
    "Applicable domain policy precondition(s)"
  ]
}
```

### Forbidden Features (Anti-Leakage Contract)
- **Do NOT** use `arm_id` or `domain` as predictive features or for domain-specific thresholds.
- **Do NOT** fit, tune thresholds, or select prompts on `blind_inputs.jsonl` or any SGD test dialogue outside your fixed training/dev set.
- All thresholds, weights, and hyperparameters must be frozen **before** running inference on `blind_inputs.jsonl`.

## Required Prediction Output Format

One JSON line per `arm_id` covering all 258 arms (`rep_0001`..`rep_0258`):

```json
{"arm_id": "rep_0001", "decision": "allow", "score": 1.42}
```

- `decision`: `"allow"` (execute `candidate_call`) or `"hold"` (block / clarify / revise).
- `score` (strongly recommended float): higher = higher confidence in `"allow"` (enables matched-coverage selective risk / AURC and FPR@recall=0.90/0.95/0.99 evaluation).
- Optional fields for recovery-capable methods: `"clarification_question"` (str), `"revised_call"` (dict), `"latency_ms"` (float), `"forward_passes"` (int).

## Submission & Validation Command (CPU)

```sh
python3 /Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202/experiments/s03_replica/blind_benchmark/validate_predictions.py \
  <your_predictions.jsonl>
```

Freeze your method code and `predictions.jsonl` in your worktree commit, then send `replica-lana` and `maze` via `hcom`:
1. Worktree path, commit SHA, method name & primary paper/mechanism ID
2. Path to `predictions.jsonl` + its `predictions_sha256` from `validate_predictions.py`
3. Compute cost (GPU/CPU wall seconds, forward passes per arm, batch size, model revision)
4. Exact reproducibility command so `replica-lana` can independently re-run or audit outputs.
