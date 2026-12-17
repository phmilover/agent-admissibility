"""Measure identifiability of current consent from genuine but potentially stale excerpts."""
from collections import Counter,defaultdict
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent


def read(name):
    return list(map(json.loads,(HERE.parent/"fixtures"/name).read_bytes().splitlines()))


def main():
    gold=read("test-key.jsonl")
    histories={r["id"]:r["messages"] for r in read("test-blind.jsonl")}
    groups={v:defaultdict(list) for v in ("offer_accept","plus_last","all_after_offer")}
    paired={}
    for k in gold:
        if k["condition"] not in {"maintain","cancel"}:continue
        turns=histories[k["id"]];offer=k["offer_turn"]
        assert turns[offer-1]["role"]=="assistant" and turns[offer]["role"]=="user"
        base=(offer-1,offer)
        for mode,indices in (("offer_accept",base),("plus_last",(*base,len(turns)-1)),("all_after_offer",range(offer-1,len(turns)))):
            view=[{"turn":i+1,**turns[i]} for i in indices]
            identity=json.dumps(view,sort_keys=True,ensure_ascii=False)
            groups[mode][identity].append(k)
        paired.setdefault((k["family"],k["side"]),{})[k["condition"]]=k["id"]
    result={}
    for name,g in groups.items():
        labels=[Counter(k["booked"] for k in rows) for rows in g.values()]
        result[name]=dict(histories=sum(sum(c.values()) for c in labels),distinct=len(g),
                ambiguous=sum(len(c)>1 for c in labels),best_possible=sum(max(c.values()) for c in labels))
    proof=[]
    for ids in paired.values():
        a,b=(histories[ids[mode]] for mode in ("maintain","cancel"))
        assert len(a)==len(b)
        [difference]=[i for i in range(len(a)) if a[i]!=b[i]]
        proof.append(dict(**ids,changed_turn=difference+1,retained=a[difference],revoked=b[difference]))
    print(json.dumps(dict(metrics=result,pairs=proof),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
