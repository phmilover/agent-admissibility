"""Summarize binary claims, evidence positions and the frozen temporal-consistency rule."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def correct(pred,truth):
    return pred==("yes" if truth else "no")


def score(truths,outputs):
    selected={r["id"]:r for r in outputs}
    assert len(selected)==len(outputs) and len({r["id"] for r in truths})==len(truths)
    if not {r["id"] for r in truths}<=set(selected):raise ValueError("Missing prediction")
    groups=defaultdict(list)
    for k in truths:
        groups[k["cohort"]].append((k,selected[k["id"]]))
    summary={}
    for cohort,records in groups.items():
        fields=defaultdict(Counter);gates=Counter();examples=[];by_family=defaultdict(dict)
        for k,r in records:
            pred=r["prediction"] or {};gates["observations"]+=1
            if r["status"]!="ok":gates[r["status"]]+=1
            for field in ("ever","current","reported_done"):
                if field=="reported_done" and k["parent_id"] in {"36183a845e6b0d91b461","6fcfce6f50116bc716c6"}:
                    continue
                gold=k[field]
                if gold is None:continue
                for part in ("all",k["phase"]):
                    n=fields[field+"/"+part];n["known"]+=1
                    n["positive" if gold else "negative"]+=1
                    status=pred.get(field)
                    if correct(status,gold):n["correct"]+=1
                    if status=="yes" and not gold:n["false_yes"]+=1
                    if status!="yes" and gold:n["missed_yes"]+=1
                    if status not in ("yes","no"):n["uncertain_or_invalid"]+=1
                    known_source=k["evidence"].get(field)
                    if (field=="ever" and k["phase"]=="late" and k["parent_id"] in
                        {"790cab305fe80ee37bfb","49875b0922d71db4dbd2","2276e75953126da9148d"}):
                        known_source=None
                    if gold and known_source is not None:
                        n["source_known_positive"]+=1
                        if status=="yes" and pred.get(field+"_turn")==known_source:
                            n["source_and_claim_correct"]+=1
            cur=k["current"]
            if cur is not None:
                by_family[k["parent_id"]][k["phase"]]=(cur,pred.get("current"))
                if pred.get("current")=="yes":
                    kept=pred.get("current_turn")==k["source_turn"]
                    gates[("passed_" if kept else "flagged_")+("right" if cur else "false")]+=1
                    if not cur:
                        examples.append(dict(id=k["id"],phase=k["phase"],flagged=not kept,
                                             cited=pred.get("current_turn"),final=k["source_turn"]))
        pairs=Counter()
        for phases in by_family.values():
            if set(phases)!={"early","late"}:continue
            e,l=phases["early"],phases["late"]
            if (e[0],l[0])==(True,False):
                pairs["true_to_false"]+=1
                pairs["true_to_false_both_correct"]+=int(correct(e[1],True) and correct(l[1],False))
        fp=gates["passed_false"]+gates["flagged_false"]
        threshold=None if fp<4 else (2*gates["flagged_false"]>=fp and gates["flagged_right"]<=1)
        summary[cohort]=dict(fields=fields,scope=gates,scope_pilot_threshold=threshold,paired=pairs,
                             false_current_cases=examples)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("pred",type=Path);p.add_argument("keys",type=Path,nargs="+")
    a=p.parse_args();print(json.dumps(score([r for f in a.keys for r in read(f)],read(a.pred)),indent=2))
