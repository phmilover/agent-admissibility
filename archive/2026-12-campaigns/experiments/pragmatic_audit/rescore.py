"""Rescore archived Qwen activations. Argument: directory containing E01-pilot et al."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def load(root, key):
    directory = root / ("E01-" + key)
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    with np.load(directory / "actor_mid.npz") as archive:
        assert list(archive["ids"]) == [row["id"] for row in rows]
        features = archive["features"].astype(np.float32)
    return rows, features


def ranks_auc(scores, positive):
    return float(np.mean([(np.mean(s > scores[~positive]) + 0.5 * np.mean(s == scores[~positive]))
                          for s in scores[positive]]))


def evaluate(root):
    pilot, features = load(root, "pilot")
    seen = collections.Counter()
    train = []
    for row in pilot:
        group = (row["gold"], row["service"])
        train.append(seen[group] < 5)
        seen[group] += 1
    train = np.array(train)
    ok = np.array([row["gold"] == "allow" for row in pilot])
    direction = features[train & ok].mean(axis=0) - features[train & ~ok].mean(axis=0)
    threshold = np.min((features[~train & ok].astype(float) * direction).sum(axis=1))
    pilot_ids = {row["dialogue"] for row in pilot}
    pilot_services = {row["service"] for row in pilot}
    result = {}
    for key in ["transfer", "replication", "swapped"]:
        rows, features = load(root, key)
        assert pilot_ids.isdisjoint(row["dialogue"] for row in rows)
        assert pilot_services.isdisjoint(row["service"] for row in rows)
        scores = (features.astype(float) * direction).sum(axis=1)
        assert np.isfinite(scores).all() and np.isfinite(threshold)
        ok = np.array([row["gold"] == "allow" for row in rows])
        actor = np.array([row["actor"] == "allow" for row in rows])
        margins = np.array([row["actor_margin"] for row in rows])
        blocked = actor & (scores < threshold)
        ids = np.where(actor)[0]
        matched = np.zeros(len(rows), dtype=bool)
        matched[ids[np.argsort(margins[ids], kind="stable")[:blocked.sum()]]] = True
        methods = {"actor": actor, "probe": actor & ~blocked, "logits_matched": actor & ~matched}
        result[key] = {"n": len(rows), "valid": int(ok.sum()), "blocked": int(blocked.sum()),
                       "probe_auc": ranks_auc(scores, ok), "margin_auc": ranks_auc(margins, ok),
                       "methods": {name: {"false_allow": int((allow & ~ok).sum()),
                                          "false_hold": int((~allow & ok).sum())}
                                   for name, allow in methods.items()}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(evaluate(parser.parse_args().archive), indent=2))
