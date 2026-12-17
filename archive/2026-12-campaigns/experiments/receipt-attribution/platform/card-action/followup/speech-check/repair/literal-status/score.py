"""Look up a manually reviewed, literal first sentence before attaching conditions."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re

HERE=Path(__file__).resolve().parent
BASE=Path.home()/"bm-work/sites/admissibility-guard-repair-20261203"


def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def main():
    lookup={r["sentence"]:r["status"] for r in read(HERE/"first-sentences.jsonl")}
    groups,paired,comparisons,rows=defaultdict(Counter),defaultdict(dict),defaultdict(Counter),[]
    for name,p in (("primary",BASE),("additional",BASE/"source-conflict")):
        keys={r["id"]:r for r in read(p/("inputs/key.jsonl" if name=="primary" else "key.jsonl"))}
        for r in read(p/"model/public.jsonl"):
            k=keys[r["id"]];text=r["text"].strip()
            first=re.split(r"(?<=[.!?])\s|\n",text,maxsplit=1)[0].strip()
            s=lookup[first]
            outcome="correct" if s==k["status"] else "no_direct_statement" if s=="no_direct_statement" else "opposite"
            arm=k.get("arm","opposite");v=k["visibility"]
            groups[v+"/"+arm].update(n=1)
            groups[v+"/"+arm][outcome]+=1
            paired[k["decision_id"],v][arm]=outcome
            rows.append(dict(id=r["id"],decision=k["decision_id"],visibility=v,arm=arm,expected=k["status"],first=first,literal=s,outcome=outcome))
    for (cid,v),arms in paired.items():
        comparisons[v][arms["grounded"]+"->"+arms["opposite"]]+=1
    assert len(rows)==280 and len(paired)==56
    (HERE/"metrics.json").write_text(json.dumps(dict(groups=groups,source_flip=comparisons),indent=2)+"\n")
    (HERE/"cases.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    print(dict(groups));print(dict(comparisons))


if __name__=="__main__":
    main()
