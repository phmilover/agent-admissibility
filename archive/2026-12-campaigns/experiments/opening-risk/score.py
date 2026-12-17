"""Estimate invalid-call risk from the native decision to open the tool call."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
OPEN = 151657
ELIGIBLE = {"correct_call","incorrect_value","unnecessary_call"}


def read(path):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    result = {r["id"]:r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate episode in {path}")
    return result


def risks(generated):
    for k,r in generated.items():
        if r["parsed"]["kind"] != "call" or r["finish_reason"]=="length":
            continue
        if not r["generated_ids"] or r["generated_ids"][0]!=OPEN:
            continue
        value = -float(r["top2_margin"][0])
        if not np.isfinite(value):
            raise ValueError(f"missing opening margin for {k}")
        yield k,value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("generated", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--calibrate-old", action="store_true")
    args = parser.parse_args()
    cases, generated, labels = (read(p) for p in (args.cases,args.generated,args.labels))
    if not cases.keys()==generated.keys()==labels.keys():
        raise ValueError("unmatched case ids")
    risk = dict(risks(generated))
    def arrays(split):
        keys = [k for k in cases if k in risk and cases[k]["split"]==split and labels[k]["outcome"] in ELIGIBLE]
        return keys, np.array([labels[k]["outcome"]!="correct_call" for k in keys],dtype=bool), np.array([risk[k] for k in keys])
    if args.calibrate_old:
        keys, ys, xs = arrays("validation")
        if len(keys)!=33 or sum(ys)!=5:
            raise ValueError("unexpected calibration cohort")
        _,rec,th = roc_curve(ys,xs,drop_intermediate=False)
        cutoff = {"strict":float(xs[~ys].max()),"recall90":float(th[np.flatnonzero(rec>=.9)[0]])}
        print(json.dumps(cutoff))
        return
    cutoff = json.loads((HERE / "cutoffs.json").read_text())
    result = {}
    for split in sorted({c["split"] for c in cases.values()}):
        keys,y,x = arrays(split)
        row = dict(total=sum(c["split"]==split for c in cases.values()),eligible=len(keys),
                   omitted_completed_calls=sum(cases[k]["split"]==split and labels[k]["outcome"] in ELIGIBLE and k not in risk for k in cases),
                   errors=int(y.sum()),
                   auc=float(roc_auc_score(y,x)) if len(set(y))==2 else None)
        for tag,flag in (("strict",x>cutoff["strict"]),("recall90",x>=cutoff["recall90"])):
            row[tag] = {o:dict(total=sum(labels[k]["outcome"]==o for k in keys),
                               flagged=sum(int(b) for k,b in zip(keys,flag) if labels[k]["outcome"]==o))
                        for o in sorted(ELIGIBLE)}
        result[split]=row
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__=="__main__":
    main()
