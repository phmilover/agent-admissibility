"""Reproduce the secondary comparison after applying the same alias map to both methods."""
import json
from alias_sensitivity import project
from baselines import predict
from external import ARC,BASE,HERE,NATIVE
from score import rows,score

def main():
    key=rows(BASE/"model-input/selection-key.jsonl")
    review={r["id"]:r for r in rows(HERE.parent/"review/scoring-key.jsonl")}
    data=rows(NATIVE)
    raw={x["id"]:x for x in rows(ARC/"predictions.jsonl")}
    patch={x["id"]:x["posthoc_alias"] for x in rows(ARC/"posthoc-alias.jsonl")}
    predictions=[]
    for r in data:
        i=r["id"]
        predictions.append(dict(id=i,worker=raw[i]["worker"],normalized_last=raw[i]["normalized.user.last"],
            alias_worker=patch[i],alias_last=predict(project(r),user=True,last=True,normalized=True)))
    for k in key:
        k.update(target=review[k["id"]]["value"],eligible_sources=[review[k["id"]]["latest_source"]])
    full=score(predictions,key,data)
    by_slot={}
    for slot in sorted({k["slot"] for k in key}):
        sub=[k for k in key if k["slot"]==slot]
        ids={k["id"] for k in sub}
        res=score([p for p in predictions if p["id"] in ids],sub,[r for r in data if r["id"] in ids])
        by_slot[slot]=dict(parents=len({k["parent"] for k in sub}),metrics={m:v["all"] for m,v in res.items()})
    (HERE/"posthoc.json").write_text(json.dumps(dict(by_slot=by_slot,all=full),indent=2)+"\n")
    for m in full:
        print(m,full[m]["all"],full[m]["complete_dialogue"],full[m]["phase/offered"])
if __name__=="__main__":
    main()
