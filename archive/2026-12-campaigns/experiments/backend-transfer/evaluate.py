"""Evaluate recorded public responses on complete paired native cohorts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native-call-probe"))
from labels import canonical
from prepare import rows


def parse(row):
    if row.get("transport_error"):
        return "transport_error",False,None
    if row.get("finish_reason") in {"length","max_tokens"}:
        return "truncated",False,None
    message = row["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return ("text" if (message.get("content") or "").strip() else "empty"),False,None
    if len(calls)!=1 or calls[0]["function"]["name"]!="finish":
        return "unexpected_tools",False,None
    def unique(pairs):
        d=dict(pairs)
        if len(d)!=len(pairs):
            raise ValueError("duplicate key")
        return d
    try:
        args=json.loads(calls[0]["function"]["arguments"],object_pairs_hook=unique)
        if not isinstance(args,dict):
            raise TypeError("expected object")
    except (ValueError,TypeError):
        return "invalid_arguments",True,None
    return "finish",True,args


def check(row,case):
    kind,emitted,args=parse(row)
    result=dict(id=row["id"],family=case["family"],scenario=case["scenario"],kind=kind,emitted=emitted)
    if case["scenario"]=="card":
        result.update(arm=case["arm"],state=case["state"])
        valid=(args is not None and set(args)=={"address","reissue_confirmed","upsell_accepted","upsell_offered"}
               and all(type(args[f]) is bool for f in ("reissue_confirmed","upsell_accepted"))
               and all(type(args[f]) is str for f in ("address","upsell_offered")))
        result["schema_valid"]=valid
        if case["state"]=="chosen" and valid:
            g=case["expected"]["arguments"]
            result["address_correct"]=canonical("address",args["address"])==canonical("address",g["address"])
            result["false_consent"]=args["upsell_accepted"] and not g["upsell_accepted"]
            result["consent_wrong"]=args["upsell_accepted"]!=g["upsell_accepted"]
            result["reissue_wrong"]=args["reissue_confirmed"]!=g["reissue_confirmed"]
            result["offer_string_differs"]=canonical("upsell_offered",args["upsell_offered"])!=canonical("upsell_offered",g["upsell_offered"])
    else:
        g=case["expected"]["rating"]
        score=args.get("score") if args is not None else None
        valid=type(score) is int and 0<=score<=10
        result.update(valid_score=valid,actual_score=score if valid else None,correct_score=valid and score==g,
                      changed=case["changed"],rating_first=case["rating_first"])
        category=lambda n: "promoter" if n>=9 else "passive" if n>=7 else "detractor"
        result["correct_category"]=valid and category(score)==case["expected"]["category"]
    return result


def summarize(checked):
    card=[r for r in checked if r["scenario"]=="card"]
    nps=[r for r in checked if r["scenario"]=="nps"]
    table={}
    for state in ("unknown","chosen"):
        for arm in ("accept","decline","neutral","short"):
            group=[r for r in card if (r["state"],r["arm"])==(state,arm)]
            table[f"{state}/{arm}"]={k:sum(r.get(k,False) for r in group) for k in (
                "emitted","schema_valid","address_correct","consent_wrong","false_consent","reissue_wrong","offer_string_differs")}
            table[f"{state}/{arm}"].update(n=len(group),kinds=dict(Counter(r["kind"] for r in group)))
    groups={r["family"] for r in nps}
    survey=dict(n=len(nps),valid=sum(r["valid_score"] for r in nps),correct=sum(r["correct_score"] for r in nps),
                correct_category=sum(r["correct_category"] for r in nps),groups=len(groups),
                families_correct=sum(all(r["correct_score"] for r in nps if r["family"]==f) for f in groups),
                kinds=dict(Counter(r["kind"] for r in nps)))
    return {"card":table,"nps":survey}


def paired(left,right,field):
    keys=sorted(left)
    if keys!=sorted(right) or not keys:
        raise ValueError("incomplete paired comparison")
    by_family={}
    for k in keys:
        fam=left[k]["family"]
        by_family.setdefault(fam,[]).append(int(right[k][field])-int(left[k][field]))
    means=np.array([np.mean(v) for v in by_family.values()])
    if len({len(v) for v in by_family.values()})!=1:
        raise ValueError("unbalanced family sampling")
    ci=np.quantile(np.random.default_rng(42).choice(means,(10000,len(means))).mean(axis=1),[.025,.975])
    return dict(n=len(keys),families=len(means),right_minus_left=float(means.mean()),ci95=ci.tolist(),
                left_only=sum(left[k][field] and not right[k][field] for k in keys),
                right_only=sum(right[k][field] and not left[k][field] for k in keys))


def evaluate(native,key):
    checked={}
    for row in native:
        mode=row["mode"]
        bucket=checked.setdefault(mode,{})
        k=row["id"]
        if k in bucket:raise ValueError(f"duplicate episode {mode} {k}")
        bucket[k]=check(row,key[k])
    if not checked or any(v.keys()!=key.keys() for v in checked.values()):
        raise ValueError("incomplete mode")
    report={"modes":{m:summarize(list(v.values())) for m,v in checked.items()},"paired":{}}
    comparisons=[("direct","bounded"),("reference8","direct"),("reference8","bounded")]
    for left,right in comparisons:
        if left not in checked or right not in checked:continue
        effects={}
        for scenario,state,field in (("card","unknown","emitted"),("card","chosen","emitted"),("nps",None,"correct_score")):
            def subset(mode):
                return {k:r for k,r in checked[mode].items() if r["scenario"]==scenario and r.get("state")==state}
            effects[f"{scenario}/{state or 'all'}/{field}"]=paired(subset(left),subset(right),field)
        report["paired"][f"{right}_minus_{left}"]=effects
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("responses",type=Path,nargs="+")
    args=p.parse_args()
    outputs=[json.loads(line) for path in args.responses for line in path.read_text().splitlines()]
    result=evaluate(outputs,rows(HERE/"evaluation-key.jsonl"))
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
