"""H36 complete-case analysis. Equal visible histories are not simulator snapshots."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .collect import PROMPTS, suffix
from .data import TRAIN, blocked, canonical, load, recoverable, signature, visible
from .features import Replay, history
from .probe import fit_predict, folds


def anchor(row, arm):
    for i, t in enumerate(row["trace"]):
        if not recoverable(t):
            continue
        if not t["result"].endswith(suffix(arm)):
            raise ValueError("Missing or wrong intervention")
        prefix = row["trace"][:i] + [dict(t, result=t["result"].removesuffix(suffix(arm)))]
        v = t["verdict"]
        key = canonical([list(visible(prefix)), t["turn"], v["violated_rule"], v["remedy_type"],
                         row["guard_name"], row["metrics"]["config_sha256"]])
        repeat = any(blocked(u) and u["turn"] > t["turn"] and signature(u) == signature(t)
                     for u in row["trace"][i+1:])
        return key, prefix, repeat
    return None


def compare(runs, encoder=None):
    counts = Counter()
    groups, x, rewards, repeats, steps, lm = [], [], [], [], [], []
    for key in sorted(set().union(*runs.values())):
        counts["total"] += 1
        if not all(key in runs[a] and not runs[a][key]["error"] for a in PROMPTS):
            counts["incomplete_or_error"] += 1
            continue
        rows = [runs[a][key] for a in PROMPTS]
        anchors = [anchor(row, a) for row, a in zip(rows, PROMPTS)]
        if not all(anchors):
            counts["missing_anchor"] += 1
            continue
        if len({a[0] for a in anchors}) != 1:
            counts["diverged"] += 1
            continue
        counts["matched"] += 1
        x.append(history(rows[0]["domain"], anchors[0][1]))
        if encoder:
            lm.append(encoder(anchors[0][1]))
        groups.append(rows[0]["cluster_id"])
        rewards.append([float(r["metrics"]["env_reward"]) for r in rows])
        repeats.append([a[2] for a in anchors])
        steps.append([r["turns"] for r in rows])
    report = dict(coverage=counts, clusters=len(set(groups)))
    if not groups:
        return report
    y = np.array(rewards)
    report["arms"] = {arm: dict(env_reward=float(y[:, j].mean()),
                                repeat=float(np.mean(repeats, axis=0)[j]),
                                turns=float(np.mean(steps, axis=0)[j]))
                      for j, arm in enumerate(PROMPTS)}
    if len(set(groups)) >= 5:
        baselines = {"history": [np.stack(x)]}
        if lm:
            states = np.stack(lm)
            baselines["full"] = [np.stack(x), states[:, :2], states[:, 2:]]
        selected = {name: np.zeros(len(y)) for name in baselines}
        best = np.zeros(len(y))
        for train, test in folds(np.array(groups)):
            for name, blocks in baselines.items():
                scores = fit_predict(blocks, y, train)
                selected[name][test] = y[test, scores[test].argmax(1)]
            best[test] = y[test, y[train].mean(0).argmax()]
        selected["fixed"] = best
        report["oof_env_reward"] = {name: float(v.mean()) for name, v in selected.items()}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    root = args.out
    if json.loads((root / "design.json").read_text())["prompts"] != PROMPTS:
        raise ValueError("Intervention version mismatch")
    runs = {a: load(root / f"{a}_episodes.jsonl", TRAIN) for a in PROMPTS}
    print(json.dumps(compare(runs, Replay() if args.replay else None), indent=2, allow_nan=False))
