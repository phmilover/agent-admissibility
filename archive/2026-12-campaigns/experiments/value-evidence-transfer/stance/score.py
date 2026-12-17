"""Compare exactly the same mentions with respect to the two independent votes."""
from collections import Counter,defaultdict
import json
from prepare import HERE,LABELS,rows,write
def score():
    index=rows(HERE/"index.jsonl")
    votes=defaultdict(list)
    for v in rows(HERE/"votes.jsonl"):votes[v["id"]].append(v["stance"])
    preds={r["id"]:r["stance"] for r in rows(HERE/"frozen/predictions.jsonl")}
    assert set(preds)==set(votes)=={r["id"] for r in index}
    totals=defaultdict(Counter); classes=defaultdict(Counter);detail=[]
    for r in index:
        id=r["id"]; split=r["split"];a,b=votes[id]; gold=a if a==b else None
        role="endorse" if "assistant" in r["roles"] else "correct"
        w=preds[id]
        for group in (split,split+"/client_only" if r["roles"]==["user"] else split+"/outside_client_only"):
            c=totals[group];c["n"]+=1
            if gold is None:
                c["disputed"]+=1;continue
            c["known"]+=1
            for name,p in (("role",role),("worker",w),("literal","endorse")):
                c[name+"/exact"]+=p==gold
                c[name+"/binary"]+=(p=="endorse")==(gold=="endorse")
                c[name+"/fp"]+=p=="endorse" and gold!="endorse"
                c[name+"/tp"]+=p==gold=="endorse"
            c["gold_positive"]+=gold=="endorse"
            c["worker_wrong_contains_false_assertion"]+=w=="endorse" and not r['known_fact']
            c["unsafe_false_assertion_in_text"]+=gold=="endorse" and not r['known_fact']
        if gold:classes[split][gold+"/"+w]+=1
        detail.append(dict(**r,worker=w,role=role,votes=[a,b],gold=gold))
    (HERE/"metrics.json").write_text(json.dumps(dict(metrics=totals,confusion=classes),indent=2,sort_keys=True)+"\n")
    write(HERE/"case-scores.jsonl",detail)
if __name__=="__main__":score()
