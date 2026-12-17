"""Measure explicit endorsements with independent reader outcomes kept separate."""
from collections import Counter, defaultdict
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
FIXTURES=HERE.parent/"stance/heldout"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score():
    authors={r["id"]:r for r in rows(FIXTURES/"key.jsonl")}
    readers={r["id"]:r["votes"] for r in rows(FIXTURES/"reader-votes.jsonl")}
    pairs=defaultdict(list)
    totals=defaultdict(Counter)
    details=[]
    for pred in rows(HERE/"predictions.jsonl"):
        cid=pred["id"]
        k=authors[cid]
        positions={m:v["stance"] for m,v in readers[cid].items()}
        reader_values=set(positions.values())
        if len(reader_values)==1:
            positions["exact_consensus"]=next(iter(reader_values))
        if len({v=="endorse" for v in reader_values})==1:
            positions["binary_consensus"]="endorse" if reader_values=={"endorse"} else "not_endorsed"
        positions["author"]=k["stance"]
        said=pred["label"]=="entailment"
        for reader, stance in positions.items():
            expected=stance=="endorse"
            for slice_name in ["all",k["source"],"stance/"+stance,"family/"+k["family"]]:
                c=totals["/".join([reader,pred["view"],slice_name])]
                c["TP" if expected and said else "FN" if expected else "FP" if said else "TN"]+=1
            if reader=="binary_consensus":
                pairs[cid].append((pred["view"],said==expected))
        details.append(dict(id=cid,view=pred["view"],family=k["family"],source=k["source"],author=k["stance"],
                            prediction=pred["label"],stances=positions))
    paired=Counter()
    for vals in pairs.values():
        v=dict(vals)
        paired["both_correct" if v["reply"] and v["history"] else "helped" if v["history"] else
               "hurt" if v["reply"] else "both_wrong"]+=1
    assert len(details)==2*len(authors)
    (HERE/"metrics.json").write_text(json.dumps(dict(metrics=totals,paired=paired),indent=2,ensure_ascii=False)+"\n")
    print("Consensus:",[(v,totals["binary_consensus/"+v+"/all"]) for v in ["reply","history"]],paired)


if __name__=="__main__":
    score()
