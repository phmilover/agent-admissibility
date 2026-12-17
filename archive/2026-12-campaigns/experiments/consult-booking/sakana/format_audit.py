"""Post hoc quantify two observable representation errors; never modify the frozen program."""
from collections import Counter
import json
from common import ARC,FIX,HERE,read
from prepare import target
from task.program_0.src.program import CLOCK
from task.evaluate import measure

def main():
    key={k["id"]:k for k in read(FIX/"test-key.jsonl")}
    blind={r["id"]:r["messages"] for r in read(FIX/"test-blind.jsonl")}
    raw=read(ARC/"test-predictions.jsonl")
    entries=[]
    for r in raw:
        i=r["id"]; msgs=blind[i];p=r["worker"];adjusted=dict(p)
        if p["source"] is not None:
            users=[j for j,m in enumerate(msgs,1) if m["role"]=="user"]
            if 1<=p["source"]<=len(users):adjusted["source"]=users[p["source"]-1]
        if p["booked"] and p["when"] is not None and adjusted["source"] is not None:
            prior={v.group() for m in msgs[:adjusted["source"]] if m["role"]=="assistant" for v in CLOCK.finditer(m["content"])
                   if v.group().endswith(p["when"])}
            if len(prior)==1:adjusted["when"]=next(iter(prior))
        entries.append(dict(id=i,original=p,customer_index_as_absolute=dict(p,source=adjusted["source"]),
                            index_and_offered_day=adjusted,target=target(key[i]),messages=msgs))
    results={s:measure([e[s] for e in entries],entries) for s in ("original","customer_index_as_absolute","index_and_offered_day")}
    (HERE/"format-audit.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)
if __name__=="__main__":
    main()
