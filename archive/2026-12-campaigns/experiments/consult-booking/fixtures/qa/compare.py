from collections import Counter
import json
from pathlib import Path
from read import DEST,HERE,MODELS

def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]

def main():
    all_votes={}
    for m in MODELS:
        files=sorted(DEST.glob(m+"-*.json"));assert len(files)==12
        obs=[]
        for path in files:
            r=json.loads(path.read_bytes());assert set(r["item_types"])<={"reasoning","agent_message"}
            obs.extend(r["votes"])
        assert len(obs)==len({r["id"] for r in obs})==96
        all_votes[m]=obs
    mapping=json.loads((HERE/"join.json").read_bytes())
    all_votes["evidence"]=[{**r,"id":mapping[r["id"]]} for r in rows(HERE/"reader-evidence.jsonl")]
    assert len(all_votes["evidence"])==12
    (HERE/"votes.json").write_text(json.dumps(all_votes,ensure_ascii=False)+"\n")
    key={r["id"]:r for split in ("dev","test") for r in rows(HERE.parent/(split+"-key.jsonl"))}
    counts=Counter();diff=[];comments=[]
    for reader,votes in all_votes.items():
        for r in votes:
            k=key[r["id"]]
            for f in ("booked","when","offer_turn","decision_turn"):
                counts[reader+"/"+k["split"]+"/"+f]+=r[f]==k[f]
                if r[f]!=k[f]:
                    diff.append(dict(reader=reader,id=r["id"],field=f,answer=r[f],author=k[f]))
            if r.get("note"):
                comments.append(dict(reader=reader,id=r["id"],note=r["note"]))
    (HERE/"summary.json").write_text(json.dumps(dict(counts=dict(counts),differences=diff,comments=comments),ensure_ascii=False,indent=2)+"\n")
    print("differences",len(diff),"comments",len(comments))

if __name__=="__main__":
    main()
