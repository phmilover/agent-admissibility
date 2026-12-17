"""Empirical ceiling for deterministic predictions with selected parts of each exchange hidden."""
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open() as stream:
        return [json.loads(line) for line in stream]


def upper_bound(rows, projection):
    visible = defaultdict(Counter)
    for row in rows:
        signature = tuple(row[name] for name in projection)
        visible[signature][row["state"]] += 1
    return dict(n=len(rows), distinct_patterns=len(visible),
                ambiguous_patterns=sum(len(v)>1 for v in visible.values()),
                max_correct=sum(max(v.values()) for v in visible.values()))


def measure():
    key = {r["id"]:r for name in ("author-key.jsonl","response-author-key.jsonl") for r in read(name)}
    assignment = {r["id"]:r["split"] for r in json.loads((HERE/"split.json").read_text())["assignment"]}
    rows = []
    for name in ("blind.jsonl","response-blind.jsonl"):
        for r in read(name):
            g = key[r["id"]]
            msg = r["messages"]
            assert msg[-2]["role"]=="assistant" and msg[-1]["role"]=="user"
            rows.append(dict(question=msg[-2]["content"], reply=msg[-1]["content"],
                             state={"offer":"accepted", "decline":"declined"}.get(g["arm"],"undecided"),
                             prefix=json.dumps(msg[:-2],ensure_ascii=False), split=assignment[r["id"]]))
    return {dataset:{"+".join(features):upper_bound(part,features) for features in
                     [("reply",),("prefix","reply"),("question",),("prefix","question"),("question","reply")]}
            for dataset,part in [("all",rows),("dev",[r for r in rows if r["split"]=="dev"]),
                                  ("test",[r for r in rows if r["split"]=="test"])]}


if __name__=="__main__":
    print(json.dumps(measure(),indent=2))
