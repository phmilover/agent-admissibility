"""Seal complete reader votes before opening fixture labels."""
from collections import Counter
import json
from read import DEST,HERE,MODELS

def main():
    all_votes={}
    for model in MODELS:
        files=sorted(DEST.glob(model+"-*.json"));assert len(files)==8
        data=[]
        for path in files:
            r=json.loads(path.read_bytes());assert set(r["item_types"])<={"reasoning","agent_message"}
            data.extend(r["votes"])
        assert len(data)==len({r["id"] for r in data})==64
        all_votes[model]=data
    (HERE/"votes.json").write_text(json.dumps(all_votes,ensure_ascii=False)+"\n")
    keys={r["id"]:r for r in map(json.loads,(HERE.parent/"key.jsonl").read_bytes().splitlines())}
    acts=dict(accept="accepts_slot",hearing="acknowledges_audio",material="accepts_material",defer="postpones_decision")
    differences=[]; notes=[]; counts=Counter()
    for model,rs in all_votes.items():
        for r in rs:
            k=keys[r["id"]]
            for field in ("act","booked","when","offer_turn","decision_turn"):
                expected=acts[k["scope"]] if field=="act" else k[field]
                counts[model+"/"+field]+=int(r[field]==expected)
                if r[field]!=expected:
                    differences.append(dict(id=r["id"],model=model,field=field,answer=r[field],expected=expected))
            if r["note"]: notes.append(dict(id=r["id"],model=model,note=r["note"]))
    (HERE/"summary.json").write_text(json.dumps(dict(n=64,counts=dict(counts),differences=differences,notes=notes),ensure_ascii=False,indent=2)+"\n")
    print(counts,differences,notes)

if __name__=="__main__":
    main()
