"""H35/H39 grouped probes, H38 prospective shadow routing on held-out folds."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import TRAIN, examples, load
from .features import LAYER, REVISION, Replay, history


def folds(groups):
    unique = np.unique(groups)
    if len(unique) < 5:
        raise ValueError("Need five task clusters")
    for test in np.array_split(np.random.default_rng(101).permutation(unique), 5):
        mask = np.isin(groups, test)
        yield ~mask, mask


def scale(x, train):
    # Each feature family has unit RMS row norm on the training fold.
    ref = x[train]
    z = (x - ref.mean(0)) / np.maximum(ref.std(0), 1e-5)
    return z.clip(-8, 8) / max(1, np.sqrt(np.square(z[train]).sum() / train.sum()))


def fit_predict(blocks, y, train):
    """Fixed L2 logistic probe. Columns of y are independent outcomes."""
    x = np.column_stack([scale(b, train) for b in blocks] + [np.ones(len(y))])
    a = x[train]
    w = np.zeros((a.shape[1], y.shape[1]))

    def sigmoid(u):
        return 1 / (1 + np.exp(-u.clip(-40, 40)))

    for _ in range(100):
        grad = a.T @ (sigmoid(a @ w) - y[train]) / len(a)
        grad[:-1] += .01 * w[:-1]
        w -= grad * (2 / (len(blocks) + 1))
    return sigmoid(x @ w)


def ap(y, scores):
    # Compute precision at the end of each tie, never break ties by label order.
    idx = np.argsort(-scores)
    end = np.r_[np.diff(scores[idx]) != 0, True]
    tp = np.cumsum(y[idx])[end]
    return float((np.diff(np.r_[0, tp]) * tp / np.arange(1, len(y)+1)[end]).sum() / tp[-1])


def bootstrap(groups, y, base, full):
    rng = np.random.default_rng(101)
    clusters = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    diffs = []
    for _ in range(1000):
        ix = np.concatenate([clusters[j] for j in rng.integers(len(clusters), size=len(clusters))])
        if 0 < y[ix].sum() < len(ix):
            diffs.append(ap(y[ix], full[ix]) - ap(y[ix], base[ix]))
    return np.percentile(diffs, [2.5, 97.5]).tolist() if len(diffs) >= 950 else None


def evaluate(groups, y, hist, lm=None):
    info = dict(n=len(y), positives=int(y.sum()), clusters=len(np.unique(groups)))
    if min(len(np.unique(groups[y == c])) for c in (0, 1)) < 5:
        return dict(info, skipped="need >=5 clusters per class")
    families = {"history": [hist]}
    if lm is not None:
        families.update(logits=[hist, lm[:, :2]], hidden=[lm[:, 2:]],
                        full=[hist, lm[:, :2], lm[:, 2:]])
    pred = {name: np.zeros(len(y)) for name in families}
    routed = np.zeros(len(y), dtype=bool)
    for train, test in folds(groups):
        if len(np.unique(y[train])) != 2:
            return dict(info, skipped="one-class training fold")
        for name, blocks in families.items():
            s = fit_predict(blocks, y[:, None], train)[:, 0]
            pred[name][test] = s[test]
            if name == "history":
                # Fit cutpoint on training scores only. Report realized cost including drift.
                routed[test] = s[test] > np.quantile(s[train], .9)
    info["AP"] = {name: ap(y, s) for name, s in pred.items()}
    info["shadow"] = dict(escalation_rate=float(routed.mean()),
                          recall=float(routed[y == 1].mean()),
                          expected_random_recall=float(routed.mean()))
    if lm is not None:
        info["delta_AP_95pct"] = {b: bootstrap(groups, y, pred[b], pred["full"])
                                  for b in ("history", "logits")}
    return info


def run(rows, encoder=None):
    data = {}
    for r in rows.values():
        cached = {}
        for label, prefix, y in examples(r):
            if y is None:
                continue
            if len(prefix) not in cached:
                cached[len(prefix)] = (history(r["domain"], prefix),
                                       encoder(prefix) if encoder else None)
            data.setdefault(label, []).append((r["cluster_id"], y, *cached[len(prefix)]))
    out = {}
    for label, items in data.items():
        groups, y, hist, lm = zip(*items)
        out[label] = evaluate(np.array(groups), np.array(y), np.stack(hist),
                              np.stack(lm) if encoder else None)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = load(args.train, TRAIN)
    report = dict(episodes=len(rows), errors=sum(bool(r["error"]) for r in rows.values()),
                  guard=next(iter(rows.values()))["guard_name"],
                  revision=REVISION if args.replay else None, layer=LAYER if args.replay else None,
                  metrics=run(rows, Replay() if args.replay else None))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
