"""Compare the lexical and model extractors on identical simulated conversations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def read_predictions(path):
    with path.open() as stream:
        cases = json.load(stream)["cases"]
    by_id = {row["id"]: row for row in cases}
    if len(cases) != len(by_id):
        raise ValueError(f"duplicate episode in {path}")
    return by_id


def compare(lexical, model):
    if lexical.keys() != model.keys():
        raise ValueError("the two extractors must see the same cohort")
    changes = defaultdict(Counter)
    changes_by_family = defaultdict(list)
    for episode, first in lexical.items():
        second = model[episode]
        if (first["family"], first["device_working"]) != (second["family"], second["device_working"]):
            raise ValueError("inconsistent ground truth")
        actual = "working" if first["device_working"] else "failing"
        before, after = first["predicted"], second["predicted"]
        changes[f"lexical_{before}_model_{after}"][actual] += 1
        def metrics(verdict):
            return np.array([verdict in ("working", "failing"), verdict == actual == "failing",
                             verdict == "working" and actual == "failing",
                             verdict == "failing" and actual == "working"], dtype=int)
        changes_by_family[first["family"]].append(np.append(metrics(after) - metrics(before),
            [1, int(actual == "failing"), int(actual == "working")]))
    families = np.stack([np.sum(rows, axis=0) for rows in changes_by_family.values()])
    total = families.sum(axis=0)
    rng = np.random.default_rng(20261203)
    bootstrap = families[rng.integers(len(families), size=(10000, len(families)))].sum(axis=1)
    effects = {}
    for i, denom, name in [(0, 4, "coverage"), (1, 5, "detected_device_failures"),
                           (2, 5, "declared_working_given_device_failure"),
                           (3, 6, "declared_failing_given_device_working")]:
        valid = bootstrap[:, denom] > 0
        differences = bootstrap[valid, i] / bootstrap[valid, denom]
        effects[name] = dict(net_count=int(total[i]), denominator=int(total[denom]),
                             fraction=float(total[i] / total[denom]),
                             family_ci95=np.quantile(differences, [.025, .975]).tolist())
    return dict(n=len(model), families=len(families), transitions=changes, model_minus_lexical=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lexical", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read_predictions(args.lexical), read_predictions(args.model)), indent=2))
