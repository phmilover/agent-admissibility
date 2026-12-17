"""Replay a correction-specific diagnostic behind a frozen E03b change detector."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "transfer"))
from confirmation import CHANGE
from learned_veto import ReplyVeto
sys.path.insert(0, str(root / "context-audit"))
from match import present


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(features, model):
    x = np.array([features[key] for key in model["features"]])
    margin = (x-model["mean"])/model["scale"] @ model["coef_after_scaling"]+model["intercept"]
    assert np.isfinite(margin)
    return float(expit(margin))


def main():
    classifier = ReplyVeto.load(root / "results/E03-dev/reply-veto.json.gz")
    threshold = json.loads((root / "results/E03b-test/metrics.json").read_text())["threshold"]
    models = json.loads((root / "retained-grounding/frozen_fits.json").read_text())
    output = {}
    for cohort, directory in [("changed","context-grounding"),("retained","retained-grounding")]:
        cases = load(root / directory / "cases.jsonl")
        observed = load(root / directory / "observations.jsonl")
        sample = [(case, row) for case, row in zip(cases, observed, strict=True)
                  if cohort == "retained" or case["split"] == "test"]
        assert len(sample) == 96
        words = [case["history"][-1]["content"] for case, _ in sample]
        estimates = classifier.scores(words)
        counts = {}
        routed = 0
        for (case, row), reply, estimate in zip(sample, words, estimates, strict=True):
            assert row["id"] == case["id"]
            review = bool(CHANGE.search(reply)) or estimate < threshold
            routed += int(review)
            for name in ("normalized_baseline", "normalized_plus_internals"):
                result = counts.setdefault(name, dict(false_allow=0, false_hold=0, correct_episodes=0))
                valid = []
                for item in row["candidates"][:1 if cohort == "retained" else 2]:
                    value = case[item["kind"]]
                    features = dict(item, norm_update=present(value,reply,True),
                                    norm_earlier=any(present(value,t["content"],True) for t in case["history"][:-1]))
                    allow = score(features, models[name]) >= .5 if review else value == case["stale"]
                    gold = cohort == "retained" or item["kind"] == "current"
                    result["false_allow"] += int(allow and not gold)
                    result["false_hold"] += int(not allow and gold)
                    valid.append(allow == gold)
                result["correct_episodes"] += int(all(valid))
        output[cohort] = dict(n=len(sample), routed=routed, methods=counts)
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
