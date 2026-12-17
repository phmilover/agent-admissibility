"""Pair recorded handler outcomes across offer wording on unresolved-address cases."""
import argparse
from collections import Counter, defaultdict
import json
from math import comb
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def summarize(key, replay, mode):
    outcomes = {r["id"]: r["outcome"] for r in replay if r["mode"] == mode and r.get("done")}
    families = defaultdict(dict)
    for row in key:
        if row.get("split", "test") != "test" or row.get("state") != "unknown":
            continue
        arms = families[row["family"]]
        assert row["arm"] not in arms
        arms[row["arm"]] = outcomes.get(row["id"], "no_terminal_record")
    assert families and all(set(arms) == {"accept", "decline", "neutral", "short"} for arms in families.values())
    counts = {arm: dict(Counter(arms[arm] for arms in families.values())) for arm in sorted(next(iter(families.values())))}
    comparisons = {}
    for status in ("declined", "reissued"):
        diff = np.array([int(arms["decline"] == status) - int(arms["accept"] == status) for _, arms in sorted(families.items())])
        plus, minus = int((diff > 0).sum()), int((diff < 0).sum())
        n = plus + minus
        p = min(1., 2 * sum(comb(n, k) for k in range(min(plus, minus) + 1)) / 2**n)
        boot = np.random.default_rng(20261203).choice(diff, size=(10000, len(diff))).mean(axis=1)
        comparisons[status] = dict(decline_only=plus, accept_only=minus, difference=float(diff.mean()),
                                   ci95=np.quantile(boot, [.025, .975]).tolist(), p_two_sided=p)
    return dict(mode=mode, families=len(families), counts=counts, decline_minus_accept=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("replay")
    parser.add_argument("mode")
    args = parser.parse_args()
    print(json.dumps(summarize(rows(args.key), rows(args.replay), args.mode), indent=2))
