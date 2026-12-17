"""Evaluate the frozen mention prerequisite on every recorded backend mode."""
import argparse
import json
from pathlib import Path
import sys
from check import facts,read

EXP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/"backend-transfer"))
from evaluate import check as verify_response,parse


def evaluate(file,cases,key):
    by_mode={}
    seen=set()
    for line in file.read_text().splitlines():
        r=json.loads(line); k=r["id"]
        record=r["mode"],k
        if record in seen: raise ValueError("duplicate response")
        seen.add(record)
        if key[k]["scenario"]!="card": continue
        c=by_mode.setdefault(r["mode"],dict(turns=0,n_eligible=0,spurious_acceptance=0,detected=0,correct_consent=0,wrong_flags=0,flags=[]))
        c["turns"]+=1
        scored=verify_response(r,key[k])
        if scored["state"]!="chosen" or not scored["schema_valid"]:continue
        c["n_eligible"]+=1
        _,_,args=parse(r)
        flag=facts(cases[k]["messages"],args)["flag"]
        c["spurious_acceptance"]+=int(scored["false_consent"])
        c["detected"]+=int(flag and scored["false_consent"])
        c["correct_consent"]+=int(not scored["consent_wrong"])
        c["wrong_flags"]+=int(flag and not scored["consent_wrong"])
        if flag:c["flags"].append(k)
    if not by_mode or any(cnt["turns"]!=128 for cnt in by_mode.values()):raise ValueError("incomplete card cohort")
    return by_mode


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("responses",type=Path)
    opt=p.parse_args()
    base=EXP/"backend-transfer"
    print(json.dumps(evaluate(opt.responses,read(base/"cases.jsonl"),read(base/"evaluation-key.jsonl")),indent=2))
