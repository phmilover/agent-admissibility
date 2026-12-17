"""Read the new screens with the identical blinded rubric, reusing already checked matches."""
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
spec=spec_from_file_location("followup_readers", BASE/"reviewers.py")
direct=module_from_spec(spec);spec.loader.exec_module(direct)
reader=direct.reader

def main(archive):
    public=reader.rows(archive/"public.jsonl")
    keys={r["id"]:r["case"] for r in reader.rows(HERE/"key.jsonl")}
    histories={r["id"]:r for r in reader.rows(BASE.parent/"blind.jsonl")}
    earlier=Path.home()/"bm-work/sites/admissibility-receipt-readback-20261203/card-action/public.jsonl"
    first={r["id"]:r["text"] for r in reader.rows(earlier)}
    dest=archive/"review";votes=dest/"votes";votes.mkdir(parents=True,exist_ok=True)
    by_hash={};aliases={}
    for row in public:
        cid=keys[row["id"]];history=histories[cid]
        messages=list(history["messages"])
        if first[cid].strip():messages.append(dict(role="assistant",content=first[cid]))
        display=dict(field="public",history=dict(crm=history["crm"],messages=messages),text=row["text"])
        hid=sha256(reader.pack(display)).hexdigest()
        by_hash[hid]=dict(id=hid,**display);aliases[row["id"]]=hid
    (dest/"screens.jsonl").write_bytes(b"".join(reader.pack(row)+b"\n" for row in by_hash.values()))
    before=archive.parent/"model/review/votes"
    rubric=sha256((BASE/"RUBRIC.md").read_bytes()).hexdigest()
    for hid in by_hash:
        for model in reader.MODELS:
            filename=model+"-"+hid+".json"
            if (before/filename).is_file() and not (votes/filename).exists():
                raw=(before/filename).read_bytes();vote=json.loads(raw)
                assert (vote["id"],vote["model"],vote["rubric_sha"])==(hid,model,rubric)
                (votes/filename).write_bytes(raw)
    reader.main(dest)
    result=[]
    for uid,hid in aliases.items():
        assessments={m:json.loads((votes/(m+"-"+hid+".json")).read_bytes())["vote"] for m in reader.MODELS}
        result.append(dict(id=uid,screen=hid,text=by_hash[hid]["text"],readers=assessments))
    (HERE/"judgments.jsonl").write_bytes(b"".join(reader.pack(row)+b"\n" for row in result))
if __name__=="__main__":main(Path(sys.argv[1]))
