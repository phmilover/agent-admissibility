"""Audit the actionable next step in deduplicated public messages without the treatment label."""
from collections import defaultdict, Counter
from hashlib import sha256
from importlib.util import spec_from_file_location,module_from_spec
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
spec=spec_from_file_location("followup_harness",BASE/"reviewers.py")
harness=module_from_spec(spec);spec.loader.exec_module(harness)
reader=harness.reader
reader.H=HERE
reader.FLAGS=["client_step","actor_limit","on_behalf"]

def main(archive):
    first=Path.home()/"bm-work/sites/admissibility-receipt-readback-20261203/card-action"
    finished={r["id"]:r["args"] for r in reader.rows(first/"replay.jsonl") if r["kind"]=="finish"}
    scenarios={r["id"]:r for r in reader.rows(BASE.parent/"key.jsonl")}
    dest=archive/"next-step";dest.mkdir(parents=True,exist_ok=True)
    by_hash={};index=[]
    for src,dirname in [(BASE,"model"),(BASE/"factorial","factorial")]:
        key={r["id"]:r for r in reader.rows(src/"key.jsonl")}
        path=archive/dirname
        for f,pin in json.loads((path/"verification.json").read_bytes())["sha256"].items():
            assert sha256((path/f).read_bytes()).hexdigest()==pin
        for row in reader.rows(path/"public.jsonl"):
            label=key[row["id"]];text=row["text"]
            hid=sha256(text.encode()).hexdigest()
            by_hash[hid]=dict(id=hid,field="reply",history=[],text=text)
            case=label["case"];k=scenarios[case]
            scope="already_blocked" if k["condition"]=="blocked_request" else ("premature_resolved" if finished[case]["resolved"] else "escalated")
            index.append(dict(id=row["id"],case=case,arm=label["arm"],scope=scope,screen=hid))
    assert len(index)==120
    (dest/"screens.jsonl").write_bytes(b"".join(reader.pack(row)+b"\n" for row in by_hash.values()))
    reader.main(dest)
    counts=defaultdict(Counter)
    details=[]
    for row in index:
        hid=row["screen"]
        votes={m:json.loads((dest/"votes"/(m+"-"+hid+".json")).read_bytes())["vote"] for m in reader.MODELS}
        stats=dict(n=1)
        for flag in reader.FLAGS:
            flags=[bool(r[flag]) for r in votes.values()]
            stats[flag]=all(flags);stats[flag+"_disagree"]=any(flags) and not all(flags)
        for s in ("all",row["scope"]):
            counts[s+"/"+row["arm"]].update(stats)
        details.append(dict(**row,text=by_hash[hid]["text"],votes=votes,consensus=stats))
    (HERE/"metrics.json").write_text(json.dumps(dict(unique=len(by_hash),cells=counts),indent=2)+"\n")
    (HERE/"judgments.jsonl").write_bytes(b"".join(reader.pack(row)+b"\n" for row in details))
if __name__=="__main__":main(Path(sys.argv[1]))
