"""Post hoc controls requested by independent reviewers. All predictions remain frozen."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from learned_veto import source_rows
from score import compare
from sgd import load_source

EXPANDED = re.compile(r"\b(no|nope|nah|not|actually|instead|change|sorry|wait|wrong|different|rather|don't|dont|can't|cant|never mind|make it)\b", re.I)


def counts(rows):
    return {method:{label:{"errors":sum(r[method]!=label for r in rows if r["gold"]==label),
                           "n":sum(r["gold"]==label for r in rows)} for label in ("allow","hold")}
            for method in ("words","expanded","combined")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train_dev_cache",type=Path)
    p.add_argument("test_cache",type=Path)
    p.add_argument("results_dir",type=Path)
    args = p.parse_args()
    services = {r["service"] for split in ("train","dev") for r in source_rows(args.train_dev_cache,split)}
    ds = {d["dialogue_id"]:d["turns"] for _,dialogs in load_source(args.test_cache) for d in dialogs}
    rows = list(map(json.loads,(args.results_dir/"predictions.jsonl").read_text().splitlines()))
    unique, seen = [], set()
    for r in rows:
        dialogue, turn = r["id"].split("/")
        reply = ds[dialogue][int(turn)]["utterance"]
        r["expanded"] = "hold" if EXPANDED.search(reply) else "allow"
        key = " ".join(reply.casefold().split())
        if key not in seen:
            seen.add(key)
            unique.append(r)
    novel = [r for r in rows if r["service"] not in services]
    rng = np.random.default_rng(7241)
    draws = {}
    for g in ("allow","hold"):
        ids = [i for i,r in enumerate(rows) if r["gold"]==g]
        draws[g] = rng.choice(ids,(10000,len(ids)))
    result = {"unique_replies":counts(unique),"new_target_services":counts(novel),
              "new_services":sorted({r["service"] for r in novel}),"all":counts(rows),
              "combined_vs_expanded":compare(rows,"combined","expanded",draws)}
    (args.results_dir/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["all"],result["combined_vs_expanded"])
