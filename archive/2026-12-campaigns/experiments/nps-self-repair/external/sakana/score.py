"""Score frozen blind predictions, expose role-specific strata and parent denominators."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from external import ARC, BASE, HERE, NATIVE, sha

def rows(path):
    return [json.loads(i) for i in path.read_text().splitlines()]

def score(pred, keys, blind):
    by_id={r["id"]:r for r in keys}
    ins={r["id"]:r for r in blind}
    assert set(by_id)==set(ins)=={r["id"] for r in pred}
    methods=sorted(set(pred[0])-{"id"})
    result={}
    for method in methods:
        scores=defaultdict(list)
        parent=defaultdict(list)
        for row in pred:
            k=by_id[row["id"]]
            r=ins[row["id"]]
            p=row[method]
            accepted=k.get("eligible_sources",[k["nominated_turn"]])
            v=p["value"]==k["target"]
            s=p["turn"] in accepted
            item=(v,s,v and s)
            parent[k["parent"]].append(item)
            for tag in ("all","phase/"+k["phase"],"ends/"+r["turns"][-1]["role"],"outcome/"+k["outcome"]):
                scores[tag].append(item)
        result[method]={
            name:dict(n=len(values),value=sum(x[0] for x in values),turn=sum(x[1] for x in values),
                      joint=sum(x[2] for x in values)) for name,values in sorted(scores.items())
        }
        result[method]["complete_dialogue"]={
            "n":len(parent),"value":sum(all(i[0] for i in x) for x in parent.values()),
            "turn":sum(all(i[1] for i in x) for x in parent.values()),
            "joint":sum(all(i[2] for i in x) for x in parent.values())}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--key",type=Path,default=BASE/"model-input/selection-key.jsonl")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    file=ARC/"predictions.jsonl"
    official=HERE.parent/"review/scoring-key.jsonl"
    assert sha(official)=="130913564bdddf36b18c1c7031d52e5a3fdee588ec3b4c31bf8d2a987febf94f"
    reviewed={r["id"]:r for r in rows(official)}
    results={}
    for mode in ("latest", "any_support"):
        keys=rows(a.key)
        for k in keys:
            g=reviewed[k["id"]]
            k["target"]=g["value"]
            k["eligible_sources"]=[g["latest_source"]] if mode=="latest" else g["supporting_sources"]
        results[mode]=score(rows(file),keys,rows(NATIVE))
    a.out.write_text(json.dumps(dict(predictions_sha256=sha(file),key_sha256=sha(official),methods=results),indent=2)+"\n")
    for m,report in results["latest"].items():
        print(m,report["all"],report["complete_dialogue"])
