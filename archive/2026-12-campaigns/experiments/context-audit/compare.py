"""Secondary locked comparison with business-friendly canonical matching."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from match import present

dirname = Path(__file__).resolve().parents[1] / "context-grounding"


def rows(filename):
    return [json.loads(line) for line in (dirname / filename).read_text().splitlines()]


def read():
    samples = {"dev": [], "test": []}
    for observation, case in zip(rows("observations.jsonl"), rows("cases.jsonl"), strict=True):
        assert (observation["split"], observation["id"]) == (case["split"], case["id"])
        features = []
        last = case["history"][-1]["content"]
        for candidate in observation["candidates"]:
            value = case[candidate["kind"]]
            updated = present(value, last, True)
            earlier = any(present(value, t["content"], True) for t in case["history"][:-1])
            features.append([candidate["logp"], candidate["maxlogit"], updated, earlier,
                             candidate["ecs_update"], candidate["ecs_prior"], candidate["pks"]])
        assert [c["kind"] for c in observation["candidates"]] == ["stale", "current"]
        samples[case["split"]].append(features)
    return {k: np.array(v, dtype=float) for k, v in samples.items()}


def summarize(score):
    return {"n": len(score), "correct_pairs": int(np.sum((score[:, 0] < .5) & (score[:, 1] >= .5))),
            "false_allow": int(np.sum(score[:, 0] >= .5)), "false_hold": int(np.sum(score[:, 1] < .5)),
            "correct_ranking": int(np.sum(score[:, 1] > score[:, 0]))}


if __name__ == "__main__":
    data = read()
    assert data["dev"].shape == data["test"].shape == (96, 2, 7)
    unresolved = data["test"][:, 0, 2] == data["test"][:, 1, 2]
    summary = {}
    predictions = {}
    for model, n_features in [("normalized_baseline", 4), ("normalized_plus_internals", 7)]:
        def matrix(split):
            return data[split][:, :, :n_features].reshape(-1, n_features)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1, random_state=17, max_iter=500))
        pipe.fit(matrix("dev"), np.tile([0, 1], 96))
        score = pipe.predict_proba(matrix("test"))[:, 1].reshape(-1, 2)
        predictions[model] = (score[:, 0] < .5) & (score[:, 1] >= .5)
        summary[model] = {"all": summarize(score), "unresolved": summarize(score[unresolved])}
    old, new = predictions.values()
    for name, mask in [("all", np.ones(96, dtype=bool)), ("unresolved", unresolved)]:
        summary[name + "_changes"] = {"fixed": int(np.sum(mask & ~old & new)),
                                     "broken": int(np.sum(mask & old & ~new))}
    print(json.dumps(summary, indent=2))
