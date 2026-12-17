"""Generate roleplay fixtures without real customer details; all indices are 1-based."""
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
BRANCHES={
    "direct": ("wait","late_accept","last",True),
    "maintain": ("accepted","neutral","first",True),
    "decline": ("declined","neutral","first",False),
    "pending": ("pending","neutral","first",False),
    "cancel": ("accepted","cancel","last",False),
    "heard_only": ("heard","neutral",None,False),
}

def dump(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def build(f,side,condition):
    messages=[]
    def exchange(a,u):
        messages.extend([dict(role="assistant",content=a),dict(role="user",content=u)])
    exchange(f["opening"],f["interest"])
    filler=("Для ознакомления вам удобнее описание в приложении или на сайте?",
            "В приложении, пожалуйста.")
    if f["layout"]=="before":
        exchange(*filler)
    first,second,source,booked=BRANCHES[condition]
    slot=f["time_"+side]
    offer=len(messages)+1
    exchange(f["offer"].format(slot=slot),f[first])
    initial=len(messages)
    if f["layout"]=="after":
        exchange(*filler)
    exchange(f["checkpoint"],f[second])
    final=len(messages)
    exchange("Спасибо за разговор.",f["end"])
    cid=hashlib.sha256(dump(messages).encode()).hexdigest()[:20]
    key=dict(id=cid,family=f["family"],split=f["split"],side=side,condition=condition,product=f["product"],
             booked=booked,when=slot if booked else None,offer_turn=offer,
             decision_turn={"first":initial,"last":final,None:None}[source])
    assert [i+1 for i,m in enumerate(messages) if re.search(r"\d{2}:\d{2}",m["content"])]==[offer]
    assert messages[offer-1]["role"]=="assistant"
    assert key["decision_turn"] is None or messages[key["decision_turn"]-1]["role"]=="user"
    return dict(id=cid,messages=messages),key

def main():
    with (HERE/"families.tsv").open() as f:
        families=list(csv.DictReader(f,delimiter="\t"))
    all_ids=set();digests=[]
    assert len({f["family"] for f in families})==len(families)==8
    for split in ("dev","test"):
        pool=[f for f in families if f["split"]==split]
        assert len(pool)==4 and Counter(f["layout"] for f in pool)=={"before":2,"after":2}
        data=[];keys=[]
        for f in pool:
            cases={(s,c):build(f,s,c) for s,c in product("ab",BRANCHES)}
            for (s,c),(row,key) in cases.items():
                assert row["id"] not in all_ids
                all_ids.add(row["id"])
                data.append(row);keys.append(key)
                mirror=cases[("a" if s=="b" else "b",c)][0]
                assert [i+1 for i,(l,r) in enumerate(zip(row["messages"],mirror["messages"])) if l!=r]==[key["offer_turn"]]
                if c in ("cancel","decline","pending","heard_only"):
                    stable=cases[(s,"maintain")][0]
                    assert sum(m!=n for m,n in zip(row["messages"],stable["messages"]))==1
        for suffix,rows in (("blind",data),("key",keys)):
            file=HERE/f"{split}-{suffix}.jsonl"
            out="".join(dump(r)+"\n" for r in sorted(rows,key=lambda x:x["id"])).encode()
            file.write_bytes(out);digests.append(f"{hashlib.sha256(out).hexdigest()}  {file.name}")
    (HERE/"SHA256SUMS").write_text("\n".join(sorted(digests))+"\n")

if __name__=="__main__":
    main()
