"""Audit where coupled histories change a frozen detector after real tool generation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from frozen import read_rows

HERE = Path(__file__).resolve().parent
VALID = {"correct_call","incorrect_value","unnecessary_call"}


def evaluate(assignment,labels,predictions):
    if labels.keys()!=assignment.keys() or not predictions.keys()<=labels.keys():
        raise ValueError("episode ids differ between artifacts")
    cells = defaultdict(Counter)
    paired = defaultdict(dict)
    for k,r in assignment.items():
        cell=cells[r["split"],r["state"],r["arm"]]
        cell["n"]+=1
        if k not in predictions or labels[k]["outcome"] not in VALID:
            continue
        fail=labels[k]["outcome"]!="correct_call"
        status="wrong" if fail else "correct"
        cell[status]+=1
        pred=predictions[k]
        for method in ("layer25","text"):
            flags=pred["flag"][method]
            cell[method+"_holds_"+status]+=int(flags["strict"])
        if r["arm"] in {"accept","decline"}:
            paired[r["split"],r["family"],r["state"]][r["arm"]]=k
    pairs=defaultdict(Counter)
    for (split,_,state),arms in paired.items():
        if len(arms)!=2:continue
        a,b=arms["accept"],arms["decline"]
        first,second=predictions[a],predictions[b]
        if first["scores"]["text"]!=second["scores"]["text"]:
            raise ValueError("different last-utterance scores in a matched pair")
        s=pairs[split,state]
        s["both_scored"]+=1
        da,db=(p["flag"]["layer25"]["strict"] for p in (first,second))
        error_a,error_b=(labels[k]["outcome"]!="correct_call" for k in (a,b))
        s["different_outcome"]+=int(error_a!=error_b)
        if da!=db:
            s["different_layer_decision"]+=1
            same_correct=error_a==error_b
            if same_correct:
                s["both_wrong" if error_a else "both_valid"]+=1
            else:
                s["distinguishes_in_right_direction" if da==error_a else "distinguishes_in_wrong_direction"]+=1
    return {"by_cell":{"/".join(k):v for k,v in sorted(cells.items())},
            "accept_decline_native_pairs":{"/".join(k):v for k,v in sorted(pairs.items())}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path);p.add_argument("predictions",type=Path)
    args=p.parse_args()
    a=read_rows(HERE.parent/"consent-transfer/assignment.jsonl")
    print(json.dumps(evaluate(a,read_rows(args.labels),read_rows(args.predictions)),indent=2))
