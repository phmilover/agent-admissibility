import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def selected():
    rows=[json.loads(l) for l in (HERE.parent/"cases-start_timestamp_ms.jsonl").read_bytes().splitlines()]
    exposed=sorted([r for r in rows if r["future_200"]],key=lambda r:r["id"])
    calls={r["call"] for r in exposed}
    controls=[]
    for r in sorted(rows,key=lambda r:hashlib.sha256(("HVBscope-v1/"+r["id"]).encode()).hexdigest()):
        if r["future"]==0 and r["underway"]==0 and r["same_words"] and r["call"] not in calls:
            controls.append(r)
            calls.add(r["call"])
            if len(controls)==8:break
    assert len(exposed)==len(controls)==8
    return exposed+controls
if __name__=="__main__":
    (HERE/"selection.json").write_text(json.dumps([r["id"] for r in selected()],indent=2)+"\n")
