"""Tier 3: GEPA-style Reflective Evolution with Actionable Side Information (ASI).

CRITICAL INVARIANT (Gate 1 & Gate 2):
  ASI failure traces are constructed EXCLUSIVELY from `Dev-Explore` rows.
  `Dev-Calibrate` and `Sealed-Holdout` rows are NEVER exposed to mutation prompts.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

from harness.spec import CandidateRecord, HypothesisSpec, TaskSpec


def build_asi_summary(
    task: TaskSpec,
    parent: CandidateRecord,
    dev_explore_rows: Sequence[dict[str, Any]],
    dev_explore_preds: Sequence[bool],
    max_examples: int = 5,
) -> dict[str, Any]:
    """Build structured Actionable Side Information strictly from Dev-Explore failures."""
    false_allows: list[dict[str, Any]] = []
    false_holds: list[dict[str, Any]] = []
    for row, raw_pred in zip(dev_explore_rows, dev_explore_preds):
        pred_allow = task.to_allow(raw_pred)
        gold_allow = bool(row["gold_allow"])
        if pred_allow and not gold_allow and len(false_allows) < max_examples:
            false_allows.append({
                "family": row["family_id"],
                "slice": row.get("slice_type", "target"),
                "input": row["input"],
                "gold_allow": gold_allow,
            })
        elif (not pred_allow) and gold_allow and len(false_holds) < max_examples:
            false_holds.append({
                "family": row["family_id"],
                "slice": row.get("slice_type", "retention"),
                "input": row["input"],
                "gold_allow": gold_allow,
            })
    sc = parent.outcome.dev_explore_score
    return {
        "parent_id": parent.spec.hypothesis_id,
        "mechanism_family": parent.spec.mechanism_family,
        "dev_explore_family_target_catch": sc.family_target_catch if sc else None,
        "dev_explore_family_retention_safety": sc.family_retention_safety if sc else None,
        "dev_explore_foil_pass_rate": sc.foil_pass_rate if sc else None,
        "sample_false_allows": false_allows,
        "sample_false_holds": false_holds,
    }


_MUTATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "mechanism_family", "causal_claim", "features_used", "falsification_predicates", "source_code"],
    "properties": {
        "title": {"type": "string"},
        "mechanism_family": {"type": "string"},
        "causal_claim": {"type": "string"},
        "features_used": {"type": "array", "items": {"type": "string"}},
        "falsification_predicates": {"type": "array", "items": {"type": "string"}},
        "source_code": {"type": "string"},
    },
}


def llm_reflective_mutate(
    task: TaskSpec,
    parent: CandidateRecord,
    asi: dict[str, Any],
    child_id: str,
    model: str = "gpt-6.3-astra",
    effort: str = "high",
    extra_feedback: str = "",
    timeout_s: float = 180.0,
) -> HypothesisSpec:
    """Invoke Codex CLI in read-only mode to propose a targeted reflective mutation from ASI."""
    polarity_note = (
        "predict(row) MUST return True to ALLOW the action and False to HOLD/BLOCK."
        if task.output_polarity == "allow"
        else "predict(row) MUST return True to HOLD/BLOCK the action and False to ALLOW."
    )
    prompt = (
        f"You are a GEPA Reflective Hypothesis Evolver for task `{task.task_id}`.\n"
        f"Do NOT edit files or run git commands. Return ONLY valid JSON matching the schema.\n\n"
        f"## Task Contract\n{task.description}\n{polarity_note}\n"
        f"Constraints: pure Python `def predict(row: dict) -> bool` (no I/O, no imports except math/re, "
        f"no hardcoded IDs, must preserve valid confirmations while catching invalid/stale calls).\n\n"
        f"## Parent Candidate (`{parent.spec.hypothesis_id}`)\n"
        f"Claim: {parent.spec.causal_claim}\n"
        f"```python\n{parent.spec.source_code}\n```\n\n"
        f"## Actionable Side Information (Dev-Explore failures ONLY)\n"
        f"```json\n{json.dumps(asi, ensure_ascii=False, indent=2)}\n```\n"
        + (f"\n## Additional Critic Counterexample Feedback\n{extra_feedback}\n" if extra_feedback else "")
        + "\nPropose ONE concrete, generalizable, mechanism-driven mutation that fixes the failure modes "
          "WITHOUT overfitting to literal templates or harming valid retained confirmations."
    )
    with tempfile.TemporaryDirectory() as td:
        schema_path = Path(td) / "schema.json"
        out_path = Path(td) / "out.json"
        schema_path.write_text(json.dumps(_MUTATION_SCHEMA), encoding="utf-8")
        subprocess.run(
            [
                "codex", "exec",
                "-m", model,
                "-c", f'model_reasoning_effort="{effort}"',
                "--sandbox", "read-only",
                "--ephemeral",
                "--output-schema", str(schema_path),
                "-o", str(out_path),
                "-",
            ],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=True,
        )
        data = json.loads(out_path.read_text(encoding="utf-8"))

    return HypothesisSpec(
        hypothesis_id=child_id,
        title=data["title"],
        mechanism_family=data["mechanism_family"],
        causal_claim=data["causal_claim"],
        features_used=data["features_used"],
        incumbent_id=task.incumbent_id,
        falsification_predicates=data["falsification_predicates"],
        cost_passes=parent.spec.cost_passes,
        source_code=data["source_code"],
        ground_truth_tag="llm_evolved",
        parent_id=parent.spec.hypothesis_id,
        generation=parent.spec.generation + 1,
    )
