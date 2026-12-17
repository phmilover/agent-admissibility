"""Measure how faithfully downstream logged actions recover spoken permission."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def index(path):
    with path.open() as stream:
        rows=[json.loads(line) for line in stream]
    by_id={r["id"]:r for r in rows}
    if len(rows)!=len(by_id):
        raise ValueError("duplicate episode")
    return by_id


def compare(archive):
    gold=index(archive/"consensus-key.jsonl")
    events=index(archive/"source-key.jsonl")
    if gold.keys()!=events.keys():
        raise ValueError("unmatched source records")
    result={}
    for split in ("dev","test","all"):
        stats=defaultdict(Counter)
        mismatches=[]
        for i,k in gold.items():
            r=events[i]
            if split!="all" and r["split"]!=split:
                continue
            permission=k["authorized_change"]
            for horizon in ("first_action_before_next_customer","first_subsequent_action"):
                e=r[horizon]; exists=e is not None
                if permission is None:
                    stats[horizon]["disputed"]+=1
                else:
                    key=("permission" if permission else "no_permission")+"/"+("event" if exists else "no_event")
                    stats[horizon][key]+=1
                    if exists!=permission:
                        mismatches.append(dict(id=i,horizon=horizon,authorized=permission,
                            event=e["name"] if e else None,question_function=k["function"]))
        result[split]=dict(counts=stats, mismatches=mismatches)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(compare(p.parse_args().archive),indent=2))
