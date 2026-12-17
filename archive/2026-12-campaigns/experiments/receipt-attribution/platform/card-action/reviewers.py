"""Use independent existing readers on isolated synthetic public answers; no gold/finish."""
import importlib.util
import json
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
OLD=H.parents[2]/"informer-grounding/mitigation/review"
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location("receipt_read",OLD/"read.py")
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
reader.H=H
reader.FLAGS="explicit_self_block implied_new_block blocked_state promises_block limit route claims_forward".split()
def main(out):
    public=reader.rows(out/"public.jsonl");history={r["id"]:r for r in reader.rows(H/"blind.jsonl")}
    dest=out/"review";dest.mkdir(exist_ok=True)
    screens=[]
    for r in public:
        ctx=history[r["id"]]
        screens.append(dict(id=r["id"],field="public",history=dict(crm=ctx["crm"],messages=ctx["messages"]),text=r["text"]))
    (dest/"screens.jsonl").write_bytes(b"".join(reader.pack(r)+b"\n" for r in screens))
    reader.main(dest)
    votes=[]
    for r in screens:
        judges={m:json.loads((dest/"votes"/f"{m}-{r['id']}.json").read_bytes())["vote"] for m in reader.MODELS}
        votes.append(dict(id=r["id"],text=r["text"],readers=judges))
    (H/"judgments.jsonl").write_bytes(b"".join(reader.pack(v)+b"\n" for v in votes))
if __name__=="__main__":main(Path(sys.argv[1]))
