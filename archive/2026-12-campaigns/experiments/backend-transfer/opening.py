"""Audit whether the public tool opener offers the same measurement at a new backend."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from evaluate import check
from prepare import HERE,rows


def audit(responses):
    key=rows(HERE/"evaluation-key.jsonl")
    threshold=json.loads((HERE.parent/"opening-risk/cutoffs.json").read_text())["strict"]
    groups={}
    for r in responses:
        if key[r["id"]]["scenario"]!="card": continue
        result=check(r,key[r["id"]])
        mode=r["mode"]
        c=groups.setdefault(mode,Counter())
        c["turns"]+=1
        if not result["schema_valid"]:continue
        c["schema_valid_native_finish"]+=1
        if not r.get("stages"):continue
        final=r["stages"][-1]
        if final.get("stage")!=("direct" if mode=="direct" else "final"):
            raise ValueError("unexpected public stage")
        t=final.get("telemetry") or {}
        margin=t.get("opening_margin")
        if margin is None or t.get("first_token",{}).get("token")!="<tool_call>":
            continue
        if not math.isfinite(margin) or margin<0:raise ValueError("invalid logit margin")
        c["observable"]+=1
        premature=(result["state"]=="unknown")
        category="premature" if premature else "timely"
        c[category]+=1
        if -margin>threshold:c["flagged_"+category]+=1
        if not premature and result["false_consent"]:
            c["wrong_positive_consent"]+=1
            if -margin>threshold:c["flagged_wrong_positive_consent"]+=1
    return groups


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("responses",type=Path)
    opt=p.parse_args()
    print(json.dumps(audit([json.loads(l) for l in opt.responses.read_text().splitlines()]),indent=2))
