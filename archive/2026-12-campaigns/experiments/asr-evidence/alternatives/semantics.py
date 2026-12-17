"""Audit predeclared recognizer-only warnings against two independent per-view readings."""
from collections import Counter,defaultdict
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))
gold={r["id"]:r for r in read(HERE.parent/"replication/consensus.jsonl")}
alarms={r["pair"]:r for r in read(HERE/"rows.jsonl")}
counts=defaultdict(Counter);cases=[]
for m in read(HERE.parent/"replication/manifest.jsonl"):
    refs={v:gold[i] for v,i in m["views"].items()}
    assert all(not r["disputed"] for r in refs.values())
    original=refs["human"]["state"];heard=refs["asr"]["state"];a=alarms[m["pair"]]
    transition="stable" if original==heard else "unclear" if heard=="unclear" else "inversion"
    c=counts[m["split"]+"/"+transition];c["n"]+=1
    for criterion in ("missing","missing_or_conflict"):
        c[criterion]+=a[criterion]
    cases.append(dict(pair=m["pair"],split=m["split"],original=original,asr=heard,change=transition,
                      missing=a["missing"],missing_or_conflict=a["missing_or_conflict"]))
print(json.dumps(dict(metrics=counts,cases=cases),indent=2))
