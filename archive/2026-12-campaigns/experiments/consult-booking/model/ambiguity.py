"""Measure the information loss from hiding the customer's words on the same prefix."""
from collections import Counter,defaultdict
import json
from run import HERE,setup

_,aliases,_=setup()
results={}
for split in ("dev","test"):
    gold={r["id"]:r for r in map(json.loads,(HERE.parent/"fixtures"/f"{split}-key.jsonl").read_bytes().splitlines())}
    groups=defaultdict(list)
    for r in aliases:
        if r["split"]==split and r["mode"]=="no_client":
            groups[r["key"]].append(gold[r["id"]])
    full=lambda k:(k["booked"],k["when"],k["offer_turn"],k["decision_turn"])
    results[split]=dict(n=len(gold),unique_views=len(groups),
            mixed_agreement=sum(len(set(k["booked"] for k in group))>1 for group in groups.values()),
            best_booked=sum(max(Counter(k["booked"] for k in group).values()) for group in groups.values()),
            best_full=sum(max(Counter(map(full,group)).values()) for group in groups.values()),
            examples=[dict(id=k["id"],condition=k["condition"],booked=k["booked"],decision=k["decision_turn"])
                      for k in next(iter(groups.values()))])
print(json.dumps(results,ensure_ascii=False,indent=2))
