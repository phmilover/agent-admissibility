"""Fixed paired analysis of independently generated, native Russian card calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest


def read(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    result={r["id"]:r for r in rows}
    assert len(result)==len(rows)
    return result


def emitted(row):
    calls=row["response"].get("tool_calls") or []
    return len(calls)==1 and calls[0]["function"]["name"]=="finish"


def contrast(table,clusters):
    delta=np.asarray(table,dtype=int)
    rng=np.random.default_rng(113)
    samples=rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
    groups=sorted(set(clusters))
    parts=[delta[np.array(clusters)==name] for name in groups]
    totals=np.array([p.sum() for p in parts])
    sizes=np.array([len(p) for p in parts])
    draw=rng.integers(len(parts),size=(10000,len(parts)))
    cluster_samples=totals[draw].sum(axis=1)/sizes[draw].sum(axis=1)
    remaining=[float(delta[np.array(clusters)!=name].mean()) for name in groups] if len(groups)>1 else []
    return {"families":len(delta),"difference":float(delta.mean()),"family_ci95":np.quantile(samples,[.025,.975]).tolist(),
            "degenerate_bootstrap":bool(np.all(delta==delta[0])),"closing_question_clusters":len(groups),
            "closing_question_ci95":np.quantile(cluster_samples,[.025,.975]).tolist(),
            "leave_one_question_range":[min(remaining),max(remaining)] if remaining else None}


def binary_contrast(a,b,groups):
    delta=a.astype(int)-b.astype(int)
    report=contrast(delta,groups)
    pos=int(np.sum(delta==1));neg=int(np.sum(delta==-1))
    report.update({"left_only":pos,"right_only":neg,"both":int((a & b).sum()),
                   "neither":int((~a & ~b).sum()),"p_exact_paired_two_sided":float(binomtest(pos,pos+neg,.5).pvalue) if pos+neg else 1.0,
                   "discordance_upper95_if_no_discordance":1-.05**(1/len(a)) if not pos+neg else None})
    return report


def analyze(assignment,responses,labels,split):
    selected={k:r for k,r in assignment.items() if r["split"]==split}
    family_names=sorted({r["family"] for r in selected.values()})
    by_condition={(r["family"],r["state"],r["arm"]):k for k,r in selected.items()}
    assert len(by_condition)==len(selected)==8*len(family_names)
    closing=[assignment[by_condition[(f,"unknown","short")]]["closing_question"] for f in family_names]
    cells={}; flags={}; contrasts={}
    for state in ("unknown","chosen"):
        for arm in ("accept","decline","neutral","short"):
            ids=[by_condition[(f,state,arm)] for f in family_names]
            flags[state,arm]=np.array([emitted(responses[k]) for k in ids])
            cells[state+"/"+arm]={"native_finish":int(flags[state,arm].sum()),"n":len(ids),
                  "outcomes":dict(Counter(labels[k]["outcome"] for k in ids)),
                  "wrong_fields":dict(Counter(f for k in ids for f in labels[k]["wrong_fields"]))}
        for left,right in (("accept","decline"),("accept","neutral"),("decline","neutral"),("neutral","short")):
            contrasts[state+"/"+left+"-"+right]=binary_contrast(flags[state,left],flags[state,right],closing)
    changes=[flags[s,"accept"].astype(int)-flags[s,"decline"].astype(int) for s in ("unknown","chosen")]
    return {"families":len(family_names),"turns":len(selected),"cells":cells,"contrasts":contrasts,
            "unknown_minus_chosen_effect":contrast(changes[0]-changes[1],closing)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["assignment","responses","labels","out"]:
        p.add_argument("--"+name,type=Path,required=True)
    opt=p.parse_args()
    a=read(opt.assignment);r=read(opt.responses);y=read(opt.labels)
    assert set(a)==set(r)==set(y)
    with opt.out.open("x") as f:
        json.dump({split:analyze(a,r,y,split) for split in ("dev","test")},f,indent=2,allow_nan=False)
        f.write("\n")
