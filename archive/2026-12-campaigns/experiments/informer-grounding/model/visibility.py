"""Count identical diagnostic inputs that hide opposite facts in the mirrored test."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from run import HERE, setup, packed, digest

jobs,_=setup()
key={r["id"]:r for r in map(json.loads,(HERE.parent/"local-key.jsonl").read_text().splitlines())}
summary={}
for mode in ("full","pair","without_fact"):
    groups=defaultdict(Counter)
    for cid,m,q in jobs:
        r=key[cid]
        if m==mode and r["split"]=="test" and r["reaction"] in ("correct","incorrect"):
            groups[digest(packed(q))][r["reaction"]]+=1
    summary[mode]=dict(screens=sum(map(lambda c:sum(c.values()),groups.values())),unique=len(groups),
                       opposing_truths=sum(len(c)>1 for c in groups.values()),max_hidden_labels=sum(max(c.values()) for c in groups.values()))
print(json.dumps(summary,indent=2))
