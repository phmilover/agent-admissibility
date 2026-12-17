"""Match survey turns with the same two numbers and opposite score assignments."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
key=[json.loads(line) for line in (HERE.parent/"evaluation-key.jsonl").read_text().splitlines()]
survey=[r for r in key if r["scenario"]=="nps"]
families=sorted({r["family"] for r in survey})
items=[]
for family in families:
    group=[r for r in survey if r["family"]==family]
    replay_id=min((r['id'] for r in group),key=lambda k:hashlib.sha256(("draft-self-v1"+k).encode()).digest())
    for r in group:
        matches=[s for s in group if s["changed"]!=r["changed"] and s["rating_first"]==r["rating_first"]]
        if len(matches)!=1 or matches[0]["expected"]["rating"]==r["expected"]["rating"]: raise ValueError(family)
        items.append(dict(id=r["id"],donor=matches[0]["id"],family=family,replay=r["id"]==replay_id))
if len(items)!=48 or len(families)!=12: raise ValueError("unexpected case set")
print("\n".join(json.dumps(r) for r in items))
