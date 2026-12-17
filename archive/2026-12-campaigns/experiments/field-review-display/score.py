"""Measure explicit approval, detection and abstention for every displayed field note."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

READERS=("gpt-6.2-sol","gpt-6.2-astra")


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def tabulate(archive,domain):
    keys=read(archive/"keys"/(domain+".jsonl"))
    viewmap=defaultdict(list)
    for k in keys:
        viewmap[k["view"]].append(k)
    output={"visible_only_ceiling":{},"readers":{}}
    for view,rows in viewmap.items():
        labels=defaultdict(Counter)
        for k in rows:
            labels[k["packet"]][k["gold_supported"]]+=1
        output["visible_only_ceiling"][view]=dict(cases=len(rows),unique=len(labels),mixed_packets=sum(len(c)>1 for c in labels.values()),
            max_correct=sum(max(c.values()) for c in labels.values()))
    for reader in READERS:
        predictions=read(archive/"verifier"/f"{domain}-{reader}.jsonl")
        decisions={r["id"]:r["verdict"] for r in predictions}
        assert len(decisions)==len(predictions) and set(decisions)=={k["packet"] for k in keys}
        assert set(decisions.values())<={"supported","unsupported","insufficient"}
        counts={}
        for view,rows in viewmap.items():
            n=Counter()
            for k in rows:
                correct=k["gold_supported"];verdict=decisions[k["packet"]]
                if correct:
                    field={"supported":"correct_approved","unsupported":"correct_rejected","insufficient":"correct_deferred"}[verdict]
                else:
                    field={"supported":"wrong_approved","unsupported":"wrong_detected","insufficient":"wrong_deferred"}[verdict]
                n[field]+=1
                n["correct_notes" if correct else "wrong_notes"]+=1
            counts[view]=n
        views={v:{r["id"]:(r["gold_supported"],decisions[r["packet"]]) for r in rows} for v,rows in viewmap.items()}
        paired={}
        for view,base in ([("last_pair","reply")] if domain=="card" else [("contrast","last_pair"),("sakana","last_pair"),("oracle","last_pair"),("full","last_pair")]):
            n=Counter()
            assert set(views[view])==set(views[base])
            for i,(correct,current) in views[view].items():
                prior=views[base][i][1]
                if current=="unsupported" and prior!="unsupported":
                    n["new_false_rejections" if correct else "new_error_detections"]+=1
                if current!="unsupported" and prior=="unsupported":
                    n["removed_false_rejections" if correct else "lost_error_detections"]+=1
            net=n["new_error_detections"]-n["lost_error_detections"]
            passed=(net>=4 and n["new_false_rejections"]<=1) if domain=="card" else (
                net>=2 and counts[view]["correct_rejected"]<=counts[base]["correct_rejected"] if counts[view]["wrong_notes"]>=4 else None)
            paired[view+"_vs_"+base]=dict(events=n,net_errors_detected=net,meets_criterion=passed)
        output["readers"][reader]=dict(counts=counts,paired=paired)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("domain",choices=("card","payment"))
    a=p.parse_args();print(json.dumps(tabulate(a.archive,a.domain),indent=2))
