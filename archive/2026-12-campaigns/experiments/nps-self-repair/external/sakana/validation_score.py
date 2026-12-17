"""Evaluate duplicate-free early/late pairs and the separate system-offer prefixes."""
from collections import Counter
import json
from pathlib import Path
from external import ARC,HERE,sha
from replicate import read,score,verify

def dump(path,rows):
    with path.open("x") as f:
        for x in rows:
            f.write(json.dumps(x)+"\n")

def main():
    verify()
    keyfile=HERE.parent/"validation/scoring-key.jsonl"
    assert sha(keyfile)=="54e0370d36d0003d7c8b5f8b52b60930c767c5f69de5a6a7eecc8473ed6e663d"
    inputs=ARC/"validation-seed-1.jsonl"
    assert sha(inputs)==sha(ARC/"validation-seed-3.jsonl")=="f8e90f0b7527225d4d05183406ee82ee5bddf11445bb355e572da38edd81a74f"
    clock=ARC/"validation-clock.jsonl"
    assert sha(clock)=="3850d277378e356957e95f5b0d6417c23b20166758875abd06b2bdad88317d1a"
    pred={x["id"]:x for x in read(inputs)}
    for x in read(clock):
        pred[x["id"]].update(x)
    keys=read(keyfile)
    methods=sorted(set(next(iter(pred.values())))-{"id"})
    report={}
    for mode in ("canonical","forced_value"):
        field="value" if mode=="canonical" else mode
        kk=[k for k in keys if k[field] is not None]
        all_parents={k["parent"] for k in keys}
        paired={f for f in all_parents if {k["phase"] for k in kk if k["parent"]==f}>={"early","late"}}
        per_method={}
        complete={}
        for m in methods:
            full=set()
            stats={}
            for cut in ("all","early","late","offered"):
                subset=[k for k in kk if cut=="all" or k["phase"]==cut]
                pairs=[(pred[k["id"]][m],k) for k in subset]
                stats[cut]=dict(n=len(pairs),value=sum(p["value"]==k[field] for p,k in pairs),
                    turn=sum(p["turn"]==k["latest_source"] for p,k in pairs),
                    joint=sum(p==dict(value=k[field],turn=k["latest_source"]) for p,k in pairs))
            for f in paired:
                if all(pred[k["id"]][m]==dict(value=k[field],turn=k["latest_source"]) for k in kk
                       if k["parent"]==f and k["phase"] in ("early","late")):
                    full.add(f)
            complete[m]=full
            per_method[m]=dict(complete=len(full),**stats)
        transitions={m:dict(gains=sorted(complete["alias_worker"]-v),losses=sorted(v-complete["alias_worker"]))
                     for m,v in complete.items() if m!="alias_worker"}
        report[mode]=dict(eligible_parents=len(paired),excluded=sorted(all_parents-paired),
                          methods=per_method,transitions=transitions)
    # Verify both primary metrics against the originally frozen independent evaluator.
    stage=ARC/"validation-scoring"
    stage.mkdir(exist_ok=True)
    for mode in report:
        field="value" if mode=="canonical" else mode
        sub=[dict(k,value=k[field]) for k in keys if k["parent"] not in report[mode]["excluded"]
             and k["phase"] in ("early","late")]
        pp=stage/(mode+"-pred.jsonl")
        kg=stage/(mode+"-key.jsonl")
        out=stage/(mode+"-checked.json")
        dump(pp,[pred[k["id"]] for k in sub])
        dump(kg,sub)
        score(pp,kg,out)
        for m,n in json.loads(out.read_text())["complete"].items():
            assert n==report[mode]["methods"][m]["complete"]
    (HERE/"validation-results.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
