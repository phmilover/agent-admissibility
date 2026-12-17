"""Use only family identity. Both modes and all variants of a family stay together."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SALT="agsci-tool-token-20261203-v1"
def rank(scenario,family):
    return hashlib.sha256(f"{SALT}/{scenario}/{family}".encode()).digest()
rows=[]
for line in (ROOT/"experiments/backend-transfer/evaluation-key.jsonl").read_text().splitlines():
    r=json.loads(line)
    rows.append({k:r[k] for k in ("id","scenario","family")})
groups={}
for scenario in sorted({r["scenario"] for r in rows}):
    families=sorted({r["family"] for r in rows if r["scenario"]==scenario},key=lambda f:rank(scenario,f))
    for j,f in enumerate(families):
        groups[scenario,f]="dev" if j<len(families)//2 else "test"
for r in rows:r["split"]=groups[r["scenario"],r["family"]]
dest=Path(__file__).with_name("split.jsonl")
dest.write_text("".join(json.dumps(r)+"\n" for r in sorted(rows,key=lambda a:a["id"])))
from collections import Counter
print(Counter((s,v) for (s,_),v in groups.items()),Counter((r["scenario"],r["split"]) for r in rows))
