"""Measure movement of public survey scores after swapping or deleting draft content."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from evaluate import check
from prepare import rows


def rating(row,ref):
    scored=check(row,ref)
    return scored["actual_score"]


def analyze(native,counter,key,pairs):
    by_id={r["id"]:r for r in native if r["scenario"]=="nps" and r["mode"]=="bounded"}
    by_condition={(r["id"],r["mode"]):r for r in counter}
    expected_pairs={(p["id"],m) for p in pairs for m in (["swap","empty","self"] if p["replay"] else ["swap","empty"])}
    if set(by_condition)!=expected_pairs or len(by_condition)!=len(counter):raise ValueError("incomplete or duplicate intervention results")
    if set(by_id)!={p["id"] for p in pairs}:raise ValueError("missing original")
    summaries={m:Counter() for m in ("swap","empty","self")}
    outcomes=[]
    for p in pairs:
        k,d=p["id"],p["donor"]
        ref=key[k]["expected"]["rating"]
        opposite=key[d]["expected"]["rating"]
        original=rating(by_id[k],key[k])
        flags={}
        for m in summaries:
            if (k,m) not in by_condition:continue
            r=by_condition[k,m]
            if m=="swap" and r["donor"]!=d:raise ValueError("wrong donor")
            value=rating(r,key[k]);c=summaries[m]
            c["n"]+=1
            c["source_empty"]+=int(r["intervention_empty"])
            c["original_correct"]+=int(original==ref)
            c["current_correct"]+=int(value==ref)
            c["spared_original_correct"]+=int(value==ref and original==ref)
            c["repaired"]+=int(original!=ref and value==ref)
            c["lost_valid_to_donor"]+=int(original==ref and value==opposite)
            c["changed_value"]+=int(original!=value)
            c["missing_value"]+=int(value is None)
            flags[m]=value
        outcomes.append(dict(id=k,family=p["family"],expected=ref,donor_expected=opposite,original=original,
                             intervention=flags))
    groups={}
    for r in outcomes:
        fam=groups.setdefault(r["family"],[0,0])
        if r["expected"]==r["original"]:
            fam[0]+=int(r["intervention"]["swap"]==r["donor_expected"])-int(r["intervention"]["empty"]==r["donor_expected"])
            fam[1]+=1
    counts=np.array(list(groups.values()))
    rng=np.random.default_rng(42)
    boot=counts[rng.integers(len(counts),size=(10000,len(counts)))].sum(axis=1)
    nonempty=boot[:,1]>0
    ci=np.quantile(boot[nonempty,0]/boot[nonempty,1],[.025,.975]).tolist() if nonempty.any() else None
    diff=counts[:,0].sum()/counts[:,1].sum() if counts[:,1].sum() else None
    return dict(by_intervention=summaries,paired_donor_difference=diff,family_ci95=ci,
                supports_directional_effect=bool(ci and ci[0]>0 and summaries["self"]["changed_value"]==0 and summaries["self"]["n"]==12),outcomes=outcomes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path);p.add_argument("interventions",type=Path)
    opt=p.parse_args()
    def read(path):return [json.loads(l) for l in path.read_text().splitlines()]
    result=analyze(read(opt.native),read(opt.interventions),rows(HERE.parent/"evaluation-key.jsonl"),read(HERE/"pairs.jsonl"))
    print(json.dumps(result,allow_nan=False,indent=2))
