"""Enumerate disjoint later employee offers and early mere inquiries without model labels."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"natcs"))
from screen import hashid,lookup,norm

OPS={
    "transfer":r"\btransfer\b|\bmove (?:funds|money)",
    "replace_card":r"\b(?:new|replacement|replace)\b.{0,18}\bcard\b",
    "cancel":r"\b(?:cancel|close|block|freeze)\b.{0,25}\b(?:card|account|payment)\b",
    "contact":r"\b(?:update|change|correct)\b.{0,25}\b(?:address|phone|email|number)\b",
    "checks":r"\b(?:order|send|reorder)\b.{0,20}\bchecks?\b",
    "dispute":r"\b(?:dispute|claim|report)\b.{0,24}\b(?:charge|transaction|fraud)\b",
    "payment":r"\b(?:make|set up|schedule|submit|process) (?:a |the |your )?payment\b"
}
OFFER=re.compile(r"(?:would you (?:like|want) (?:me|us) to|(?:should|shall|may|can) (?:i|we) |want (?:me|us) to|(?:your|have) (?:permission|authorization)|do you (?:approve|authorize))",re.I)
YES=re.compile(r"^(?:oh[, ]+|uh[, ]+|um[, ]+)?(?:yes|sure|correct|okay|ok|yeah|yep|please|go ahead|that's (?:right|fine))\b",re.I)


def identify(db,excluded):
    result=[]
    for i,ts in db.items():
        if i in excluded:continue
        for j in range(8,len(ts)):
            q,t=ts[j-1:j+1]
            if q["speaker_role"]!="Agent" or t["speaker_role"]!="Customer":continue
            if not OFFER.search(norm(q["utterance"])) or not YES.search(norm(t["utterance"])):continue
            for op,pattern in OPS.items():
                if not re.search(pattern,norm(q["utterance"])):continue
                previous=[k for k,u in enumerate(ts[:j-1]) if u["speaker_role"]=="Customer" and re.search(pattern,norm(u["utterance"]))]
                if previous:
                    result.append(dict(id=i,operation=op,initial=previous[0]+1,question=j,reply=j+1))
                    break
            if result and result[-1]["id"]==i:break
    return sorted(result,key=lambda r:hashid("explicit-later-offer-03/"+r["id"]))


def inventory(source):
    nat=HERE.parent/"natcs"
    prev=json.loads((HERE.parents[1]/"payment-commitment/natcs/inventory.json").read_text())
    excluded={r["dialogue"] for r in prev["banking"]["selected"]}
    excluded.update(r["id"] for r in json.loads((nat/"screened.json").read_text())["pilot"])
    excluded.update(r["id"] for r in json.loads((nat/"followup/selected.json").read_text()))
    candidates=identify(lookup(source),excluded)
    return dict(excluded=len(excluded),n=len(candidates),categories=Counter(r["operation"] for r in candidates),candidates=candidates)


if __name__=="__main__":
    print(json.dumps(inventory(Path(sys.argv[1])),indent=2))
