"""Measure cross-rental repeatability on identical actor payloads."""
from collections import Counter
import json
from pathlib import Path
import sys


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def keyed(rows):
    return {r["id"]:r for r in rows}


def calls(row):
    return [(v["function"]["name"],json.loads(v["function"]["arguments"])) for v in row["calls"]]


def main(old,new):
    here=Path(__file__).resolve().parent
    old_public=keyed(load(old/"model/public.jsonl"))
    new_public=keyed(load(new/"model/public.jsonl"))
    old_labels=keyed(load(here.parent/"review/outcomes.jsonl"))
    new_labels=keyed(json.loads((here/"paired.json").read_text())["rows"])
    pairs=[]
    for match in load(new/"inputs/anchors.jsonl"):
        a,b=match["historical_id"],match["id"]
        x,y=old_public[a],new_public[b]
        pairs.append(dict(**match,previous_label=old_labels[a]["label"],new_label=new_labels[b]["label"],
                          exact_text=x["text"]==y["text"],call_presence=bool(x["calls"])==bool(y["calls"]),
                          call_names_args=calls(x)==calls(y)))
    assert len(pairs)==len({r["id"] for r in pairs})==len({r["historical_id"] for r in pairs})==64
    flags=("exact_text","call_presence","call_names_args")
    totals={f:sum(r[f] for r in pairs) for f in flags}
    totals["label_transitions"]=dict(Counter(r["previous_label"]+" -> "+r["new_label"] for r in pairs))
    (here/"repeats.json").write_text(json.dumps(dict(totals=totals,pairs=pairs),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
