"""Prospective second Taskmaster selection; all predictors frozen before collection."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from alias_sensitivity import project
from baselines import predict
from external import HERE,run,sha

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def verify():
    hashes=json.loads((HERE/"REPLICATION-FREEZE.json").read_text())
    for name,value in hashes.items():
        assert sha(HERE/name)==value,name

def infer(blind,out):
    data=read(blind)
    assert len({r["id"] for r in data})==len(data)
    converted=[project(r) for r in data]
    worker=HERE/"frozen/program.py"
    unchanged=run(worker,data)
    modified=run(worker,converted)
    with out.open("x") as f:
        for r,c,raw,new in zip(data,converted,unchanged,modified):
            flags=dict(user=True,last=True,normalized=True)
            record=dict(id=r["id"],worker=raw,alias_worker=new,
                        last=predict(r,**flags),alias_last=predict(c,**flags))
            f.write(json.dumps(record)+"\n")
    print(len(data),sha(blind),sha(out))

def score(predictions,key,out):
    data=read(predictions)
    by_id={r["id"]:r for r in read(key)}
    assert len(data)==len(by_id) and {r["id"] for r in data}==set(by_id)
    methods=["worker","last","alias_worker","alias_last"]
    family={}
    totals={m:Counter() for m in methods}
    for record in data:
        k=by_id[record["id"]]
        family.setdefault(k["parent"],{}).setdefault(k["phase"],{})
        dest=family[k["parent"]][k["phase"]]
        assert not dest
        for m in methods:
            p=record[m]
            v=p["value"]==k["value"]
            t=p["turn"]==k["latest_source"]
            dest[m]=v and t
            totals[m].update(n=1,value=int(v),turn=int(t),joint=int(v and t))
    assert all(set(v)=={"early","late"} for v in family.values())
    passed={m:{f for f,v in family.items() if all(s[m] for s in v.values())} for m in methods}
    changes={}
    for m in ["worker","last","alias_last"]:
        changes[m]=dict(gain=sorted(passed["alias_worker"]-passed[m]),
                        loss=sorted(passed[m]-passed["alias_worker"]))
    result=dict(n_parents=len(family),complete={m:len(s) for m,s in passed.items()},
                transitions_against_alias_worker=changes,per_prefix=totals,
                predictions_sha256=sha(predictions),key_sha256=sha(key))
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result["complete"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest="action",required=True)
    i=s.add_parser("infer")
    i.add_argument("blind",type=Path)
    i.add_argument("out",type=Path)
    e=s.add_parser("score")
    e.add_argument("predictions",type=Path)
    e.add_argument("key",type=Path)
    e.add_argument("out",type=Path)
    a=p.parse_args()
    verify()
    if a.action=="infer":
        infer(a.blind,a.out)
    else:
        score(a.predictions,a.key,a.out)
