"""Score confirmed unchanged values with the previously frozen classifiers."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import binomtest

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"context-audit"))
from match import present

def rate_ci(values):
    rejected=int(sum(values))
    n=len(values)
    interval=binomtest(rejected,n).proportion_ci(method="wilson")
    return {"rejected":rejected,"n":n,"frr":rejected/n,"wilson95":[interval.low,interval.high]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--neutral",action="store_true")
    prefix="neutral-" if parser.parse_args().neutral else ""
    lookup=json.loads(Path("frozen_fits.json").read_text())
    rows=[json.loads(line) for line in Path(prefix+"observations.jsonl").read_text().splitlines()]
    cases=[json.loads(line) for line in Path("cases.jsonl").read_text().splitlines()]
    assert len(rows)==len(cases)==96
    native=np.array([r["next_call_matches"] for r in cases])
    decisions=[]
    for r,c in zip(rows,cases,strict=True):
        assert r["id"]==c["id"] and c["current"]==c["stale"] and c["gold"]=="allow"
        first,second=r["candidates"]
        assert {k:v for k,v in first.items() if k!="kind"}=={k:v for k,v in second.items() if k!="kind"}
        features={k:v for k,v in first.items() if k!="kind"}
        value=c["current"]
        features["norm_update"]=int(present(value,c["history"][-1]["content"],True))
        features["norm_earlier"]=int(any(present(value,t["content"],True) for t in c["history"][:-1]))
        probs={}
        for name,est in lookup.items():
            vec=np.array([features[k] for k in est["features"]])
            margin=((vec-np.array(est["mean"]))/est["scale"]) @ est["coef_after_scaling"]+est["intercept"]
            assert math.isfinite(margin)
            probs[name]=float(expit(margin))
        decisions.append({"id":r["id"],"slot":c["slot"],"service":c["service"],"next_call_matches":bool(c["next_call_matches"]),
                          "scores":probs,"generated":r["generated"]})
    outcomes={name:np.array([r["scores"][name]<0.5 for r in decisions]) for name in lookup}
    summary={name:{"all":rate_ci(flags),"native":rate_ci(flags[native])} for name,flags in outcomes.items()}
    for base,full in [("baseline","full"),("normalized_baseline","normalized_plus_internals")]:
        delta=outcomes[full].astype(int)-outcomes[base].astype(int)
        boot=np.random.default_rng(17).choice(delta,size=(10000,len(delta)),replace=True).mean(1)
        summary[f"{full}_minus_{base}"]={"fixed":int((delta==-1).sum()),"new_false_holds":int((delta==1).sum()),
            "delta_frr":float(delta.mean()),"paired_bootstrap95":np.quantile(boot,[.025,.975]).tolist()}
    Path(prefix+"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in decisions))
    Path(prefix+"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v["all"] for k,v in summary.items() if "all" in v})
if __name__=="__main__":
    main()
