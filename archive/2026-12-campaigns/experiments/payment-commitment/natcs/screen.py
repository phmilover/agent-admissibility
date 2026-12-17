"""Count explicit timing commitments in published banking and financial roleplays."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

REV="969b95a0d7365fbc6cd0e05989f1be6b44e6680c"
ROOT=f"https://raw.githubusercontent.com/amazon-science/dstc11-track2-intent-induction/{REV}/dstc11"
PAY=r"(?:pay(?:ing|ment)?|repay|make (?:my|the|a|that) payment)"
FIRST=re.compile(r"\b(?:i(?:'ll| will| can| cannot| can't| won’t| won't| am going to| plan to| intend to)|we(?:'ll| will| can| cannot| can't| won't))\b.{0,45}?\b"+PAY+r"\b",re.I)
TIME=re.compile(r"\b(?:by|before|due|late|tomorrow|today|friday|monday|tuesday|wednesday|thursday|weekend|next week|next month|on time|end of|payday)\b",re.I)
MOVE=re.compile(r"\b(?:postpone|defer|extend|reschedule|extension|push back|move (?:my|the) (?:due date|payment))\b",re.I)


def screen(raw):
    counts=Counter()
    selected=[]
    roles=Counter()
    for line in raw.splitlines():
        obj=json.loads(line);turns=obj["turns"];counts["dialogues"]+=1
        found=set()
        for i,t in enumerate(turns):
            role=t["speaker_role"].lower()
            roles[role]+=1
            if role!="customer":
                continue
            u=t["utterance"].replace("’","'")
            p=bool(FIRST.search(u)); tim=bool(TIME.search(u))
            m=bool(MOVE.search(u) and re.search(r"pay|loan|bill|credit",u,re.I))
            tags=[name for cond,name in [(p,"first_person_pay"),(p and tim,"first_person_pay_with_time"),(m,"reschedule_with_payment")] if cond]
            if tags:
                found.update(tags);counts.update([name+"_turns" for name in tags])
                selected.append(dict(dialogue=sha256(str(obj["dialogue_id"]).encode()).hexdigest()[:20],turn=i+1,tags=tags))
        counts.update([name+"_dialogues" for name in found])
    if not roles["customer"]:
        raise ValueError(f"No customer turns in source, roles {roles}")
    return dict(counts=counts,roles=roles,sha256=sha256(raw).hexdigest(),selected=selected)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);a=p.parse_args()
    a.archive.mkdir(exist_ok=True,parents=True)
    data={}
    for domain in ("banking","finance"):
        path=a.archive/(domain+".jsonl")
        if not path.exists():
            raw=urlopen(f"{ROOT}/test-{domain}/dialogues.jsonl",timeout=60).read()
            json.loads(raw.splitlines()[-1])
            tmp=path.with_suffix(".part");tmp.write_bytes(raw);tmp.replace(path)
        data[domain]=screen(path.read_bytes())
    print(json.dumps(data,indent=2))
