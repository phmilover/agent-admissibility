"""Audit the fixed verifiers on actual generated arguments, grouped by the semantic review."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from match import present

here = Path(__file__).resolve().parent
grounding = here.parent / "context-grounding"
retained = here.parent / "retained-grounding"


def indexed(path, split=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if split:
        rows = [r for r in rows if r["split"] == split]
    index = {r["id"]:r for r in rows}
    assert len(index) == len(rows)
    return index


def evaluate():
    original = indexed(grounding / "observations.jsonl", "test")
    reviews = indexed(here / "semantic-generation.jsonl")
    observations = indexed(retained / "generated-observations.jsonl")
    cases = indexed(retained / "generated-cases.jsonl")
    assert set(observations) == set(cases) == {i for i, r in original.items() if r["generated"] is not None}
    models = json.loads((retained / "frozen_fits.json").read_text())
    metrics, examples = {}, {}
    for model_key, model in models.items():
        counts = Counter()
        for i, row in observations.items():
            case = cases[i]
            value = original[i]["generated"]
            assert value == case["current"] == case["stale"]
            label = reviews[i]["classification"] if i in reviews else original[i]["generation_outcome"]
            f, duplicate = row["candidates"]
            assert all(f[k] == duplicate[k] for k in f if k != "kind")
            inputs = dict(f)
            inputs["norm_update"] = present(value, case["history"][-1]["content"], True)
            inputs["norm_earlier"] = any(present(value,t["content"],True) for t in case["history"][:-1])
            x = np.array([inputs[k] for k in model["features"]])
            margin = (x-model["mean"])/model["scale"] @ model["coef_after_scaling"] + model["intercept"]
            assert np.isfinite(margin)
            decision = "allow" if margin >= 0 else "hold"
            counts[label,decision] += 1
            if label == "stale":
                examples.setdefault(i,{})[model_key] = dict(decision=decision, score=float(expit(margin)))
        metrics[model_key] = {label:{d:counts[label,d] for d in ["allow","hold"]}
                              for label in sorted({label for label,_ in counts})}
    return dict(n=len(observations), metrics=metrics, stale_examples=examples)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
