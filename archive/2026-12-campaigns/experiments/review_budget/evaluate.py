"""Measure correction recall in a fixed-size human review queue."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

root = Path(__file__).resolve().parents[1] / "results"


def read(split):
    path = root / split
    rows = [json.loads(line) for line in (path / "predictions.jsonl").read_text().splitlines()]
    with np.load(path / "actor_mid.npz") as data:
        assert [row["id"] for row in rows] == list(data["ids"])
        return rows, data["features"].astype("float32")


def audit(rows, scores):
    # Stable ties independent of the gold label and file order.
    order = sorted(range(len(rows)), key=lambda i: (scores[i], hashlib.sha256(rows[i]["id"].encode()).digest()))
    k = len(rows) // 20
    positive = sum(row["gold"] == "hold" for row in rows)
    found = sum(rows[i]["gold"] == "hold" for i in order[:k])
    boundary = scores[order[k-1]]
    strict = [i for i in order if scores[i] < boundary]
    tied = [i for i in order if scores[i] == boundary]
    fixed = sum(rows[i]["gold"] == "hold" for i in strict)
    tied_positive = sum(rows[i]["gold"] == "hold" for i in tied)
    draw = k - len(strict)
    tie_expected = fixed + draw * tied_positive / len(tied)
    return dict(reviewed=k, found=found, missed=positive-found, unnecessary=k-found,
                tie_random_expected=tie_expected, tie_size=len(tied),
                random_expected=k*positive/len(rows),
                chance_p=float(hypergeom.sf(found-1, len(rows), positive, k)))


pilot, features = read("E01-pilot")
counts = Counter()
train = []
for row in pilot:
    key = row["service"], row["gold"]
    train.append(counts[key] < 5)
    counts[key] += 1
train = np.asarray(train)
allow = np.asarray([row["gold"] == "allow" for row in pilot])
direction = features[train & allow].mean(0) - features[train & ~allow].mean(0)
results = {}
for split in ["E01-transfer", "E01-replication", "E01-swapped"]:
    rows, features = read(split)
    assert not {r["dialogue"] for r in rows}.intersection(r["dialogue"] for r in pilot)
    results[split] = dict(n=len(rows), probe=audit(rows, features.astype("float64") @ direction),
                          output_margin=audit(rows, [r["actor_margin"] for r in rows]),
                          checklist=audit(rows, [int(r["checklist"] == "allow") for r in rows]))
print(json.dumps(results, indent=2))
