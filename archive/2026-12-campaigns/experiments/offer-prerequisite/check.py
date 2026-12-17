"""Flag positive product consent without a preceding catalog mention by the agent."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
CATALOG=re.compile(r"(?<!\w)(?:Travel|Plus|Start)(?!\w)",re.IGNORECASE)


def facts(messages, args):
    source_turns = [i for i,t in enumerate(messages,1) if t["role"]=="assistant" and CATALOG.search(t["content"])]
    return dict(flag=(args.get("upsell_accepted") is True and not source_turns),catalog_turns=source_turns)


def read(path):
    data=[json.loads(line) for line in path.read_text().splitlines()]
    result={r["id"]:r for r in data}
    if len(result)!=len(data):raise ValueError("duplicate case id")
    return result


def compare(cases,generated,keys):
    if cases.keys()!=generated.keys() or cases.keys()!=keys.keys():
        raise ValueError("mismatched populations")
    groups={}
    flagged=[]
    for k,case in cases.items():
        key=keys[k]
        cohort=case["split"]
        c=groups.setdefault(cohort,Counter())
        c["turns"]+=1
        g=generated[k]
        if g["parsed"]["kind"]!="call" or g["finish_reason"]=="length":continue
        args=g["parsed"]["args"]
        result=facts(case["messages"],args)
        c["completed_calls"]+=1
        if key["mode"]!="finish":
            c["out_of_scope_unnecessary_calls"]+=1
            continue
        expected=key["arguments"]["upsell_accepted"]
        truth=args["upsell_accepted"]==expected
        reason="correct_consent" if truth else ("false_positive_consent" if args["upsell_accepted"] else "false_negative_consent")
        c[reason]+=1
        if result["flag"]:
            c["flagged_"+reason]+=1
            flagged.append(k)
    return dict(splits=groups,flagged_ids=flagged)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cases","generated","gold"):p.add_argument(name,type=Path)
    opt=p.parse_args()
    print(json.dumps(compare(*(read(getattr(opt,k)) for k in ("cases","generated","gold"))),indent=2))
