"""Recompute pair, checkpoint and uninterrupted-script success from E02 decisions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(rows, method):
    by_pair = defaultdict(list)
    by_episode = defaultdict(list)
    confusion = {s: Counter() for s in (0, 1)}
    by_case = defaultdict(Counter)
    for r in rows:
        decision = r["runtime"]["decision"] if method == "runtime" else r[method]
        match = r["gold"] == decision
        by_episode[r["episode"]].append(match)
        if r["step"] == 0:
            by_pair[r["pair"]].append(match)
            by_case[r["case"]]["correct"] += int(match)
            by_case[r["case"]]["total"] += 1
        confusion[r["step"]][r["gold"]+"/"+decision] += 1
    assert all(len(x) == 2 for x in [*by_pair.values(), *by_episode.values()])
    return {"focal_pairs_correct": sum(all(v) for v in by_pair.values()),
            "pairs": len(by_pair),"scripted_episodes_correct":sum(all(v) for v in by_episode.values()),
            "episodes":len(by_episode),"confusion":{s:dict(v) for s,v in confusion.items()},
            "focal_by_case":dict(by_case)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    folder = p.parse_args().directory
    rows = list(map(json.loads,(folder/"predictions.jsonl").read_text().splitlines()))
    methods = ["runtime",*(mode+"_"+s for mode in ("actor","guard","events") for s in ("ABC","BCA"))]
    metrics = {m:summarize(rows,m) for m in methods}
    (folder/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    for m, result in metrics.items():
        print(m, result["focal_pairs_correct"],result["scripted_episodes_correct"],result["confusion"][0])
