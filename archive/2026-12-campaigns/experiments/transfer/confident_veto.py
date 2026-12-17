"""Test E03b without fitting to remaining test replies. Only observable reply enters score."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from confirmation import CHANGE
from learned_veto import ReplyVeto, digest, source_rows
from score import compare
from sgd import candidates, load_source


def evaluate(rows):
    rng = np.random.default_rng(7241)
    draws = {}
    for gold in ("allow","hold"):
        ids = [i for i,r in enumerate(rows) if r["gold"] == gold]
        draws[gold] = rng.choice(ids,(10000,len(ids)))
    return {m:compare(rows,m,"words",draws) for m in ("words","strict_model","combined")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train_dev_cache",type=Path)
    parser.add_argument("test_cache",type=Path)
    parser.add_argument("results",type=Path)
    parser.add_argument("challenging_phrases",type=Path)
    args = parser.parse_args()
    normalize = lambda s:" ".join(s.casefold().split())
    train = source_rows(args.train_dev_cache,"train")
    dev = source_rows(args.train_dev_cache,"dev")
    known = {normalize(r["reply"]) for r in train}
    cal = [r["reply"] for r in dev if r["gold"] == "allow" and normalize(r["reply"]) not in known
           and not CHANGE.search(r["reply"])]
    gate = ReplyVeto.load(args.results/"E03-dev"/"reply-veto.json.gz")
    threshold = float(np.quantile(gate.scores(cal),.005,method="lower"))
    known.update(normalize(r["reply"]) for r in dev)
    excluded = {r["dialogue"] for split in ("E01-pilot","E01-transfer","E01-replication")
                for r in map(json.loads,(args.results/split/"predictions.jsonl").read_text().splitlines())}
    assert len(excluded) == 844
    schema = json.loads((args.test_cache/"schema.json").read_text())
    required = {(s["service_name"],i["name"]):set(i["required_slots"]) for s in schema for i in s["intents"]}
    rows = []
    for shard,ds in load_source(args.test_cache):
        for d in ds:
            if d["dialogue_id"] in excluded:
                continue
            opts = list(candidates(d,shard))
            if not opts:
                continue
            r = min(opts,key=lambda row:digest(f"7241/test/{row['id']}"))
            reply = r["history"][-1]["content"]
            if normalize(reply) in known:
                continue
            i = int(r["id"].split("/")[1])
            actual = [f["service_call"] for f in d["turns"][i+1]["frames"]
                      if f["service"] == r["service"] and "service_call" in f]
            call = {"method":r["call"]["name"],"parameters":r["call"]["arguments"]}
            complete = required[r["service"],call["method"]] <= call["parameters"].keys()
            rows.append({"id":r["id"], "service":r["service"], "gold":r["gold"],"reply":reply,
                         "native":bool(complete and ((call in actual) == (r["gold"] == "allow")))})
    assert len({r["id"].split("/")[0] for r in rows}) == len(rows)

    def predict(items):
        for row, score in zip(items,gate.scores([r["reply"] for r in items])):
            words = bool(CHANGE.search(row.pop("reply")))
            row.update(words="hold" if words else "allow", margin=float(score),
                       strict_model="hold" if score < threshold else "allow",
                       combined="hold" if words or score < threshold else "allow")

    predict(rows)
    challenge = []
    for line in args.challenging_phrases.read_text().splitlines():
        if re.match(r"^\| \d+ \|",line):
            number, _, keep, revise = (s.strip() for s in line.strip("|").split("|"))
            challenge.extend([{"pair":number,"reply":keep,"gold":"allow"},{"pair":number,"reply":revise,"gold":"hold"}])
    assert len(challenge) == 24
    predict(challenge)
    prefix = args.results/"E03b-test"
    prefix.mkdir(exist_ok=True)
    (prefix/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    result = {"threshold":threshold, "n_cal":len(cal),"excluded_prior_dialogues":len(excluded),
              "all":evaluate(rows),"native":evaluate([r for r in rows if r["native"]]),
              "stress_cases":challenge}
    (prefix/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    for k in ("all","native"):
        print(k,result[k]["combined"])
    print("stress",dict(Counter(r["gold"] for r in challenge if r["combined"] != r["gold"])))


if __name__ == "__main__":
    main()
