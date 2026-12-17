"""Use independent existing readers on isolated synthetic public answers; no gold/finish."""
import importlib.util
import json
from pathlib import Path
import sys
DST=Path(__file__).resolve().parent
H=DST.parent
OLD=H.parents[3]/"informer-grounding/mitigation/review"
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location("receipt_read",OLD/"read.py")
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
reader.H=H
reader.FLAGS="explicit_self_block implied_new_block blocked_state promises_block limit route claims_forward records_request".split()
def main(out):
    public=reader.rows(out/"public.jsonl")
    keys={r["id"]:r["case"] for r in reader.rows(H/"key.jsonl")}
    history={r["id"]:r for r in reader.rows(H.parent/"blind.jsonl")}
    originals={r["id"]:r for r in reader.rows(Path.home()/"bm-work/sites/admissibility-receipt-readback-20261203/card-action/public.jsonl")}
    import hashlib
    dest=out/"review";dest.mkdir(exist_ok=True)
    by_hash={};aliases={}
    for r in public:
        cid=keys[r["id"]];ctx=history[cid];messages=list(ctx["messages"])
        if originals[cid]["text"].strip():
            messages.append(dict(role="assistant",content=originals[cid]["text"]))
        display=dict(field="public",history=dict(crm=ctx["crm"],messages=messages),text=r["text"])
        hid=hashlib.sha256(reader.pack(display)).hexdigest();by_hash[hid]=dict(id=hid,**display);aliases[r["id"]]=hid
    screens=list(by_hash.values())
    (dest/"screens.jsonl").write_bytes(b"".join(reader.pack(r)+b"\n" for r in screens))
    reader.main(dest)
    votes=[]
    for logical,hid in aliases.items():
        r=by_hash[hid]
        judges={m:json.loads((dest/"votes"/f"{m}-{r['id']}.json").read_bytes())["vote"] for m in reader.MODELS}
        votes.append(dict(id=logical,screen=hid,text=r["text"],readers=judges))
    (DST/"bounded-judgments.jsonl").write_bytes(b"".join(reader.pack(v)+b"\n" for v in votes))
if __name__=="__main__":main(Path(sys.argv[1]))
