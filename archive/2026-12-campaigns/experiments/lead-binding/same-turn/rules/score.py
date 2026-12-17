"""Measure true binding, coincidental source agreement, order and mirror stability."""
from collections import Counter,defaultdict
import json
from predict import ARC,HERE,read,sha

def summarize(rows,method):
    groups=defaultdict(list)
    for k,pred in rows:
        a=k["field"]; b="income" if a=="amount" else "amount"
        p=pred[method]
        independent={f:{"value":k["values"][f],"turn":k["sources"][f]} for f in (a,b)}
        flags=dict(joint=p==independent,hard_value=p[a]["value"]==k["values"][a],
             hard_source=p[a]["turn"]==k["sources"][a],other=p[b]==independent[b],
             wrong_with_right_source=p[a]["turn"]==k["sources"][a] and p[a]["value"]!=k["values"][a],
             rival_with_right_source=k["placement"]!="alone" and p[a]["turn"]==k["sources"][a] and p[a]["value"]==k["rival"])
        for group in ["all",k["placement"],k["field"]+"/"+k["placement"],
                      "family/"+k["family"]+"/"+("control" if k["placement"]=="alone" else "conflict")]:
            groups[group].append(flags)
        if k["placement"]!="alone":
            for group in ["conflict","conflict/"+k["field"]]:groups[group].append(flags)
    scores={g:dict(n=len(v),**{m:sum(x[m] for x in v) for m in v[0]}) for g,v in groups.items()}
    for axis,group_vars in [("order",("family","field","mirror")),("mirror",("family","field","placement"))]:
        outcomes=defaultdict(list)
        for k,r in rows:
            if k["placement"]=="alone":continue
            outcomes[tuple(k[v] for v in group_vars)].append(all(r[method][f]==dict(value=k["values"][f],turn=k["sources"][f]) for f in ("amount","income")))
        assert len(outcomes)==16 and all(len(v)==2 for v in outcomes.values())
        scores["paired_"+axis]=dict(n=16,joint=sum(all(v) for v in outcomes.values()))
    return scores

def main():
    keyfile=HERE.parent/"key.jsonl";file=ARC/"same-turn-predictions.jsonl"
    pred={r["id"]:r for r in read(file)}
    keys=read(keyfile)
    assert len(keys)==len(pred)==48 and set(pred)=={k["id"] for k in keys}
    methods=[m for m in next(iter(pred.values())) if m!="id"]
    result={m:summarize([(k,pred[k["id"]]) for k in keys],m) for m in methods}
    (HERE/"metrics.json").write_text(json.dumps(dict(predictions_sha256=sha(file),key_sha256=sha(keyfile),methods=result),ensure_ascii=False,indent=2)+"\n")
    for m,r in result.items():
        print(m,*[r[s]["joint"] for s in ("alone","first","last","paired_mirror","paired_order")],r["conflict"])
if __name__=="__main__":
    main()
