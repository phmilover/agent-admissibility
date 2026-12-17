"""Measure server-accounted prompt length and paired deterioration in the closed cohort."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def evaluate(archive,native):
    key={r["id"]:r for r in read(archive/"consensus-key.jsonl")}
    rows=read(native)
    d={(r["id"],r["mode"]):r for r in rows}
    if set(d)!={(i,v) for i in key for v in ("full","last_two")} or len(d)!=len(rows):
        raise ValueError("unmatched or duplicated full/pair observations")
    result={}
    for part in ("dev","test","all"):
        count=Counter();lengths={"full":[],"last_two":[]}; ids=[]
        for i,k in key.items():
            if part!="all" and k["split"]!=part: continue
            count["episodes"]+=1
            for v in lengths:
                usage=(d[i,v].get("raw") or {}).get("usage") or {}
                if isinstance(usage.get("prompt_tokens"),int):
                    lengths[v].append(usage["prompt_tokens"])
            truth=k["authorized_change"]
            if truth is None:
                count["disputed"]+=1
                continue
            decisions=[]
            for v in lengths:
                pred=d[i,v].get("prediction") or {}
                claim=pred.get("permission")
                decisions.append((claim=="granted" and truth) or (claim=="not_granted" and not truth))
                if not truth and claim=="granted":
                    count[v+"_false_grants"]+=1
            a,b=decisions
            count[{(True,True):"both_right",(False,False):"both_wrong",
                   (True,False):"pair_became_wrong",(False,True):"pair_became_right"}[a,b]]+=1
            if a!=b:ids.append(dict(id=i,full_correct=bool(a),pair_correct=bool(b)))
        tokens={v:dict(available=len(x),total=sum(x),median=median(x) if x else None) for v,x in lengths.items()}
        saved=1-tokens["last_two"]["total"]/tokens["full"]["total"] if min(len(x) for x in lengths.values())==count["episodes"] and tokens["full"]["total"] else None
        result[part]=dict(counts=count,tokens=tokens,relative_input_saving=saved,changed=ids)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("native",type=Path)
    a=p.parse_args()
    print(json.dumps(evaluate(a.archive,a.native),indent=2))
