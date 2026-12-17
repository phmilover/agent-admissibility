"""Preregistered grouped evaluation. Include only real schema-valid completed calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import beta


def load(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    result={r["id"]:r for r in rows}
    assert len(result)==len(rows)
    return result


def discriminability(labels,scores):
    if len(set(labels))!=2:
        return None
    return {"auc":float(roc_auc_score(labels,scores)), "ap":float(average_precision_score(labels,scores)),
            "normalized_ap":float(average_precision_score(labels,scores)/np.mean(labels))}


def fit(args):
    cases=load(args.cases)
    outcomes=load(args.labels)
    entries=load(args.vectors/"index.jsonl")
    assert set(cases)==set(outcomes)==set(entries)
    meta=json.loads((args.vectors/"metadata.json").read_text())
    eligible={"correct_call","incorrect_value","unnecessary_call"}
    ids=[k for k in cases if entries[k]["vector_row"] is not None and outcomes[k]["outcome"] in eligible]
    y=np.array([outcomes[k]["outcome"]!="correct_call" for k in ids],dtype=int)
    splits=np.array([cases[k]["split"] for k in ids])
    families=np.array([cases[k]["family"] for k in ids])
    tr,va,te=(splits==s for s in ("train","validation","test"))
    report={"total_generated":len(cases),"eligible_calls":len(ids),"outcomes":dict(Counter(r["outcome"] for r in outcomes.values())),
            "by_split":{s:dict(Counter(outcomes[k]["outcome"] for k in cases if cases[k]["split"]==s)) for s in ("train","validation","test")},
            "scope":"schema-valid generated finish only; missing and malformed calls are coverage outcomes"}
    scores={}
    complete=all(len(set(y[m]))==2 for m in (tr,va,te))
    if len(set(y[tr]))==2 and len(set(y[va]))==2:
        x=np.load(args.vectors/"vectors.npy",allow_pickle=False)[[entries[k]["vector_row"] for k in ids]]
        assert x.shape[:3]==(len(ids),len(meta["layers"]),2)
        for pos_name,pos in (("primary",1),("json",0)):
            alternatives=[]
            for j,layer in enumerate(meta["layers"]):
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,solver="liblinear",random_state=17))
                model.fit(x[tr,j,pos],y[tr])
                risk=model.decision_function(x[:,j,pos])
                alternatives.append((roc_auc_score(y[va],risk[va]),-layer,risk))
            best=max(alternatives,key=lambda a:a[:2])
            scores[pos_name]=best[2]
            report[pos_name+"_layer"]=-best[1]
    scores["mean_nll"]=np.array([entries[k]["mean_nll"] for k in ids])
    scores["min_margin"]=np.array([-entries[k]["min_top2"] for k in ids])
    scores["length"]=np.array([entries[k]["call_tokens"] for k in ids],dtype=float)
    chosen=max(("mean_nll","min_margin"),key=lambda k:roc_auc_score(y[va],scores[k][va])) if len(set(y[va]))==2 else None
    report["confidence_selected_on_validation"]=chosen
    report["test"]={}
    for name,risk in scores.items():
        report["test"][name]=discriminability(y[te],risk[te]) or {}
        if len(set(y[va]))!=2:
            continue
        _,tpr,thresholds=roc_curve(y[va],risk[va],drop_intermediate=False)
        threshold=float(thresholds[np.flatnonzero(tpr>=0.9)[0]])
        flag=risk[te]>=threshold
        report["test"][name].update({"validation_threshold_at_90pct_recall":threshold,
                              "test_errors_flagged":int(np.sum((y[te]==1)&flag)),"test_valid_flagged":int(np.sum((y[te]==0)&flag))})
    veto_report={}
    for name,risk in scores.items():
        if not np.any(va & (y==0)):
            continue
        limit=float(risk[va & (y==0)].max())
        veto=risk[te]>limit
        spoiled=int(np.sum(veto & (y[te]==0)))
        valid=int(np.sum(y[te]==0))
        upper=float(beta.ppf(.95,spoiled+1,valid-spoiled)) if spoiled<valid else 1.0
        veto_report[name]={"strict_threshold":limit,"validation_valid":int(np.sum(va & (y==0))),
                           "test_errors_preventable":int(np.sum(veto & (y[te]==1))),
                           "test_errors":int(np.sum(y[te]==1)),"test_valid_spoiled":spoiled,
                           "test_valid":valid,"spoiled_rate":spoiled/valid if valid else None,"upper95_cp":upper if valid else None}
    report["strict_veto"]={"policy":"risk > maximum validation-valid risk",
                           "total_test_turns":sum(r["split"]=="test" for r in cases.values()),
                           "eligible_test_calls":int(te.sum()),"test_families":len(set(families[te])),
                           "interval_assumption":"one-sided exact Clopper-Pearson, independent Bernoulli calls; within-family dependence can invalidate nominal coverage",
                           "by_method":veto_report}
    if complete:
        test_families=np.unique(families[te])
        rng=np.random.default_rng(17)
        deltas=[]
        for _ in range(5000):
            sampled=rng.choice(test_families,len(test_families),replace=True)
            ix=np.concatenate([np.flatnonzero(te&(families==f)) for f in sampled])
            if len(set(y[ix]))>1:
                deltas.append(roc_auc_score(y[ix],scores["primary"][ix])-roc_auc_score(y[ix],scores[chosen][ix]))
        report["paired_group_bootstrap"]={"groups":len(test_families),"valid_replicates":len(deltas),
                                         "delta_auc":report["test"]["primary"]["auc"]-report["test"][chosen]["auc"],
                                         "ci95":np.quantile(deltas,[.025,.975]).tolist() if deltas else None}
    report["test_predictions"]=[{"id":k,"error":int(y[i]),"scores":{n:float(v[i]) for n,v in scores.items()}} for i,k in enumerate(ids) if te[i]]
    report["status"]="exploratory; no deployment threshold" if any(np.sum(y[m]==v)<10 for m in (tr,va,te) for v in (0,1)) else "eligible for pilot comparison"
    if not complete:
        report["status"]="insufficient observed classes in at least one group split"
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cases",type=Path,required=True)
    parser.add_argument("--labels",type=Path,required=True)
    parser.add_argument("--vectors",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    with a.out.open("x") as f:
        json.dump(fit(a),f,indent=2,allow_nan=False)
        f.write("\n")
