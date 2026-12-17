"""Externally score active slot, customer source, and product separately."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from common import ARC,FIX,HERE,read,sha
from prepare import target

def summarize(keys,by_id,method):
    groups=defaultdict(list)
    mirrors=defaultdict(list)
    transitions=defaultdict(dict)
    fails=[]
    for k in keys:
        truth=target(k);p=by_id[k["id"]][method]
        flags={f:p[f]==truth[f] for f in p}
        flags["joint"]=all(flags[f] for f in ("booked","when","source"))
        flags["all_fields"]=flags["joint"] and flags["interest"]
        flags["false_booked"]=p["booked"] and not truth["booked"]
        flags["missed_booking"]=truth["booked"] and not p["booked"]
        flags["orphan_time"]=not p["booked"] and p["when"] is not None
        for group in ("all","state/"+k["condition"],"family/"+k["family"]):
            groups[group].append(flags)
        mirrors[k["family"],k["condition"]].append(flags["joint"])
        transitions[k["family"],k["side"]][k["condition"]]=flags
        if not flags["all_fields"]:fails.append(dict(id=k["id"],family=k["family"],
             state=k["condition"],target=truth,predicted=p))
    out={g:dict(n=len(v),**{f:sum(x[f] for x in v) for f in v[0]}) for g,v in groups.items()}
    assert len(mirrors)==24 and all(len(v)==2 for v in mirrors.values()) and len(transitions)==8
    out["pairs"]=dict(mirrors_n=24,mirrors_both_joint=sum(all(v) for v in mirrors.values()),families_times=8,
        direct_and_maintain_joint=sum(x["direct"]["joint"] and x["maintain"]["joint"] for x in transitions.values()),
        maintain_and_cancel_joint=sum(x["maintain"]["joint"] and x["cancel"]["joint"] for x in transitions.values()),
        maintain_and_cancel_with_interest=sum(x["maintain"]["all_fields"] and x["cancel"]["all_fields"] for x in transitions.values()))
    out["failures"]=fails
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--key",type=Path,default=FIX/"test-key.jsonl")
    a=p.parse_args()
    file=ARC/"test-predictions.jsonl";pred={r["id"]:r for r in read(file)}
    keys=read(a.key)
    assert len(keys)==len(pred)==48 and set(pred)=={k["id"] for k in keys}
    report=dict(predictions_sha256=sha(file),key_sha256=sha(a.key),methods={
       m:summarize(keys,pred,m) for m in ("worker","presence","event")})
    (HERE/"heldout.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    for m,r in report["methods"].items():print(m,r["all"],r["pairs"])
