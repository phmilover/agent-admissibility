"""Measure whether a reader keeps the two values in one correction distinct."""
from collections import Counter, defaultdict
from pathlib import Path
from score import rows, key, gpu_id, STANCE, NL, SITE

HERE=Path(__file__).resolve().parent
import json

def main():
    cards=rows(STANCE/"heldout/blind.jsonl")
    votes={r["id"]:r["votes"] for r in rows(STANCE/"heldout/reader-votes.jsonl")}
    worker={r["id"]:r["stance"]=="endorse" for r in rows(STANCE/"frozen/heldout-predictions.jsonl")}
    models={}
    for path,tag,positive in [(NL/"predictions.jsonl","int8","entailment"),(NL/"batching/fp32-heldout.jsonl","fp32","entailment")]:
        for r in rows(path):
            models.setdefault(tag+"_"+r["view"],{})[r["id"]]=r["label"]==positive
    for r in rows(SITE/"admissibility-stance-qwen-20261203/model/predictions.jsonl"):
        models.setdefault("qwen_"+r["mode"],{})[r["id"]]=r.get("stance")=="endorse"
    models["sakana"]=worker
    screens=defaultdict(list)
    for c in cards:
        screens[key([c["context"],c["reply"]])].append(c)
    totals=defaultdict(Counter)
    details=[]
    for sid,cs in screens.items():
        if len(cs)!=2: continue
        ids=[key(c) for c in cs]
        gold=[{v["stance"]=="endorse" for v in votes[i].values()} for i in ids]
        if not all(len(x)==1 for x in gold): continue
        pair=[next(iter(x)) for x in gold]
        if sum(pair)!=1:continue
        row=dict(screen=sid,ids=ids,labels=pair,results={})
        for name,answers in models.items():
            idx=[gpu_id(c) for c in cs] if name.startswith("qwen") else ids
            actual=[answers[i] for i in idx]
            result="correct" if actual==pair else "both_endorsed" if all(actual) else "neither" if not any(actual) else "reversed"
            totals[name][result]+=1;row["results"][name]=result
        details.append(row)
    (HERE/"contrast.json").write_text(json.dumps(dict(metrics=totals,details=details),indent=2)+"\n")
    print(len(details),dict(totals))
if __name__=="__main__":
    main()
