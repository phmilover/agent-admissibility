"""Reassign the two known values in the prior dialogue while holding the final reply fixed."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import tempfile
import json
import sys
from infer import classify

HERE=Path(__file__).resolve().parent
FX=HERE.parent/"stance/heldout"
def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def main(model):
    cards=rows(FX/"blind.jsonl")
    keys=rows(FX/"key.jsonl")
    contexts=defaultdict(dict)
    for r in cards:
        c=r["context"]
        contexts[c[0]["content"]][json.dumps(c,ensure_ascii=False)]=c
    assert len(contexts)==8 and all(len(c)==2 for c in contexts.values())
    results={}
    with tempfile.TemporaryDirectory() as loc:
        for mode in ["original","swap","greeting"]:
            inputs=[]
            for r in cards:
                c=r["context"]
                alt,=[v for v in contexts[c[0]["content"]].values() if v!=c]
                assert alt[:2]==c[:2]
                view={"original":c,"swap":alt,"greeting":c[:2]}[mode]
                inputs.append(dict(r,context=view))
            path=Path(loc)/(mode+".jsonl")
            path.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in inputs))
            out=Path(loc)/(mode+"-scores.jsonl")
            classify(path,model,out,batch_size=1)
            results[mode]=rows(out)
    by=defaultdict(Counter)
    details=[]
    for j,k in enumerate(keys):
        rest={mode:v[2*j] for mode,v in results.items()}
        assert len({json.dumps(x["probabilities"],sort_keys=True) for x in rest.values()})==1
        context={mode:v[2*j+1] for mode,v in results.items()}
        assert all(r["value"]==cards[j]["value"] for r in (*rest.values(),*context.values()))
        context["reply"]=rest["original"]
        labels={m:r["label"]=="entailment" for m,r in context.items()}
        delta=context["swap"]["probabilities"]["entailment"]-context["original"]["probabilities"]["entailment"]
        for src,dst in [("reply","greeting"),("greeting","original"),("original","swap")]:
            for group in ("all",k["source"],k["stance"]):
                by[f"{src}/{dst}/{group}"][f"{int(labels[src])}_to_{int(labels[dst])}"]+=1
        details.append(dict(id=k["id"],labels=labels,delta_swap=delta,source=k["source"],stance=k["stance"]))
    summary=dict(changes=by,median_absolute_delta=median(abs(r["delta_swap"]) for r in details),n=len(details))
    (HERE/"intervention.json").write_text(json.dumps(dict(**summary,rows=details),indent=2,ensure_ascii=False)+"\n")
    print(summary["changes"]["original/swap/all"],summary["median_absolute_delta"])


if __name__=="__main__":
    main(Path(sys.argv[1]))
