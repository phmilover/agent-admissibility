"""Audit whether a claim about a new permission cites the current exchange."""
from collections import Counter
import json
from pathlib import Path

BASE=Path.home()/"bm-work/sites/admissibility-human-reference-20261203"


def read(name):
    return [json.loads(l) for l in (BASE/name).read_text().splitlines()]


def audit():
    keys={r["id"]:r for r in read("consensus-key.jsonl")}
    dialogs={r["id"]:r["turns"] for r in read("blind.jsonl")}
    outcomes=read("model/native.jsonl")
    assert len(outcomes)==len({(r["id"],r["mode"]) for r in outcomes})==216
    groups={}
    for r in outcomes:
        k=keys[r["id"]]
        if k["authorized_change"] is None:
            continue
        g=groups.setdefault(k["split"]+"/"+r["mode"],Counter())
        positive=k["authorized_change"]
        p=r["prediction"] or {}
        g["true_grants" if positive else "true_non_grants"]+=1
        if p.get("permission")!="granted":
            continue
        turns=dialogs[r["id"]];assert turns[-1]["role"]=="customer"
        scoped=p["source_turn"]==len(turns)
        g[("kept_" if scoped else "sent_to_review_")+("correct" if positive else "false")]+=1
    return groups


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
