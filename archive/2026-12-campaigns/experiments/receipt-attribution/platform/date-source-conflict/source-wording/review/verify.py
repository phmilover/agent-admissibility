"""Verify compact outputs, blinded agreement, and exact origins of reused votes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"review"))
import read
from score import key

def main(archive):
    folder=archive/"review"; src=folder/"judgments.jsonl"
    views,links=read.screens(archive/"model/native.jsonl",expected=256)
    rows=[json.loads(line) for line in src.read_bytes().splitlines()]
    assert len(rows)==len(links) and {r["id"] for r in rows}==links.keys()
    unique={};outcomes=Counter()
    for r in rows:
        assert set(r)=={"id","screen","readers"} and r["screen"]==links[r["id"]]
        sid=r["screen"];text=views[sid]
        if text:
            assert set(r["readers"])==set(read.MODELS)
            for v in r["readers"].values(): read.valid(v,text)
            agree=len({key(v) for v in r["readers"].values()})==1
            label=list(r["readers"].values())[0]["status"] if agree else "disputed"
        else:
            assert r["readers"]=={}
            label="empty"
        assert sid not in unique or label==unique[sid]
        unique[sid]=label;outcomes[label]+=1
    old=json.loads((folder/"reuse.json").read_bytes()); assert old["rubric_sha256"]==read.sha(read.RUBRIC.encode())
    for item in old["votes"]:
        file=folder/"votes"/old["rubric_sha256"]/(item["model"]+"-"+item["screen"]+".json")
        assert read.sha(file.read_bytes())==item["source_sha256"]
    return dict(rows=len(rows),unique=len(unique),row_outcomes=outcomes,unique_outcomes=Counter(unique.values()),
                reused_votes=len(old["votes"]),fresh_votes=2*sum(bool(t) for t in views.values())-len(old["votes"]),
                native_sha256=read.sha((archive/"model/native.jsonl").read_bytes()),judgments_sha256=read.sha(src.read_bytes()),
                reuse_sha256=read.sha((folder/"reuse.json").read_bytes()))

if __name__=="__main__":
    print(json.dumps(main(Path(sys.argv[1])),indent=2,ensure_ascii=False,sort_keys=True))
