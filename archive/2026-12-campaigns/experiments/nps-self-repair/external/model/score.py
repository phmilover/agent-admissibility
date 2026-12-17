"""Score candidate identity separately from a customer's evidence turn on nested prefixes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(key,output):
    modes=("full","anonymous","customer")
    ref={r["id"]:r for r in key}
    assert len(ref)==len(key)==32
    preds={(r["id"],r["mode"]):r["prediction"] for r in output}
    assert len(preds)==len(output)==96
    cases=[]
    for cid,k in ref.items():
        for mode in modes:
            pred=preds[cid,mode]
            valid=pred is not None
            value=None if not valid else pred["value"]
            turn=None if not valid else pred["turn"]
            expected=k["target"]
            # Null means the annotator could not establish the target. Preserve ambiguity
            # separately and exclude that case from point-accuracy denominators.
            good=valid and value==expected if expected is not None else None
            turns=k.get("acceptable_turns",[k["nominated_turn"]])
            cases.append(dict(id=cid,parent=k["parent"],phase=k["phase"],outcome=k["outcome"],mode=mode,
                              target=expected,observed=value,observed_turn=turn,valid=valid,
                              value_correct=good,latest_source_and_value_correct=(good and turn==k["nominated_turn"]) if turns else None,
                              source_and_value_correct=(good and turn in turns) if turns else None))
    counts=defaultdict(Counter)
    pairs=defaultdict(dict)
    for r in cases:
        for g in (r["mode"]+"/all",r["mode"]+"/"+r["phase"]):
            c=counts[g];c["checkpoints"]+=1
            if not r["valid"]:c["invalid"]+=1
            if r["observed"] is None and r["valid"]:c["abstained"]+=1
            if r["value_correct"] is not None:c["known"]+=1;c["value_correct"]+=int(r["value_correct"])
            if r["source_and_value_correct"] is not None:
                c["source_known"]+=1;c["source_and_value_correct"]+=int(r["source_and_value_correct"])
                c["latest_source_and_value_correct"]+=int(r["latest_source_and_value_correct"])
        if r["phase"] in ("early","late"):
            pairs[(r["parent"],r["outcome"],r["mode"])][r["phase"]]=r["value_correct"]
    joint={}
    for (parent,outcome,mode),x in pairs.items():
        assert set(x)=={"early","late"}
        joint[parent,outcome,mode]=all(x.values()) if None not in x.values() else None
    paired=defaultdict(Counter)
    for (parent,outcome,mode),v in joint.items():
        if v is not None:
            c=paired[mode+"/"+outcome];c["known"]+=1;c["both_correct"]+=v
    net={}
    for mode in modes[1:]:
        c=Counter()
        for (parent,outcome,m),v in joint.items():
            w=joint[parent,outcome,mode]
            if m!="full" or v is None or w is None:continue
            c["families"]+=1;c["gained"]+=v and not w;c["lost"]+=w and not v
        net["full_vs_"+mode]=c
    return dict(counts=counts,paired=paired,net=net,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("key",type=Path);p.add_argument("responses",type=Path)
    p.add_argument("--review",type=Path)
    a=p.parse_args();keys=read(a.key)
    if a.review:
        independent={r["id"]:r for r in read(a.review)}
        assert set(independent)=={r["id"] for r in keys}
        for row in keys:
            v=independent[row["id"]]
            assert (v["parent"],v["phase"],v["slot"])==(row["parent"],row["phase"],row["slot"])
            row.update(target=v["value"],nominated_turn=v["latest_source"],acceptable_turns=v["supporting_sources"])
    print(json.dumps(score(keys,read(a.responses)),indent=2))
