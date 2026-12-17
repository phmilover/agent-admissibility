"""Label randomization within pilot services and within-service AUROC on test."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

root = Path(__file__).resolve().parents[1] / "results"


def read(split):
    path = root / split
    rows = [json.loads(line) for line in (path / "predictions.jsonl").read_text().splitlines()]
    with np.load(path / "actor_mid.npz") as data:
        assert list(data["ids"]) == [r["id"] for r in rows]
        return rows, data["features"].astype(np.float64)


def service_auc(rows, scores):
    """Macro-average over services containing both classes."""
    services = np.array([r["service"] for r in rows])
    risk = np.array([r["gold"] == "hold" for r in rows])
    by_service = []
    for service in sorted(set(services)):
        subset = services == service
        positive = risk[subset]
        n, m = positive.sum(), (~positive).sum()
        if n and m:
            ranks = rankdata(scores[subset], axis=0)
            by_service.append((ranks[positive].sum(axis=0) - n*(n+1)/2) / (n*m))
    return np.mean(by_service, axis=0), len(by_service)


pilot, x = read("E01-pilot")
counts = Counter()
selected = []
for i, row in enumerate(pilot):
    key = row["service"], row["gold"]
    if counts[key] < 5:
        selected.append(i)
    counts[key] += 1
rows = [pilot[i] for i in selected]
risk = np.array([r["gold"] == "hold" for r in rows])
services = np.array([r["service"] for r in rows])
labels = np.tile(risk[:, None], (1, 1000))
rng = np.random.default_rng(20261202)
for col in range(1, labels.shape[1]):
    for service in sorted(set(services)):
        subset = services == service
        labels[subset, col] = rng.permutation(risk[subset])
directions = x[selected].T @ (labels / labels.sum(0) - (~labels) / (~labels).sum(0))
for split in ["E01-transfer", "E01-replication", "E01-swapped"]:
    test, features = read(split)
    auc, groups = service_auc(test, features @ directions)
    print(json.dumps(dict(split=split, services=groups, macro_auc=auc[0],
                          null_median=float(np.median(auc[1:])), null_q95=float(np.quantile(auc[1:], .95)),
                          randomization_p=(1+int(np.sum(auc[1:] >= auc[0])))/len(auc))))
