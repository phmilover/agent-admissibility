"""Evaluator-only: join frozen blind scores to the withheld SGD labels."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"context-audit"))
from match import present

def load_map(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    result={r["id"]:r for r in rows}
    assert len(result)==len(rows)
    return result

def collect(input_dir,score_dir,key_dir):
    groups={k:[] for k in ("fit","calibration","test","external")}
    for split in ("dev","test","external"):
        cases=load_map(input_dir/f"{split}-inputs.jsonl")
        scores=load_map(score_dir/f"{split}-scores.jsonl")
        keys=load_map(key_dir/f"{split}-key.jsonl")
        assert cases.keys()==scores.keys()==keys.keys()
        for id_,case in cases.items():
            label=keys[id_]
            expected=label["expected_index"]
            assert expected in (0,1)
            history=case["history"]
            features=[]
            for item,option in zip(scores[id_]["candidate_scores"],case["options"],strict=True):
                features.append([item["full"],float(present(option,history[-1]["content"],True)),
                    float(any(present(option,t["content"],True) for t in history[:-1])),
                    item["delta_last"],item["delta_early"]])
            groups[label["partition"]].append({"id":id_,"x":features,"expected":expected,
                "affirm":label["kind"]=="affirmation","early":scores[id_]["early_index"] is not None})
    return groups

def summarize(score,threshold,rows):
    n=len(rows)
    affirmed=np.array([r["affirm"] for r in rows])
    expected=np.array([r["expected"] for r in rows])
    accept=score>=threshold
    allow=accept[np.arange(n),expected]
    false=accept[np.arange(n),1-expected]
    holds=int((~allow[affirmed]).sum())
    n_aff=int(affirmed.sum())
    upper=float(beta.ppf(.95,holds+1,n_aff-holds)) if holds<n_aff else 1.
    result={"threshold":float(threshold),"n":n,"affirmations":n_aff,"corrected":n-n_aff,"affirm_false_hold":holds,
            "upper_onesided_95_affirm_frr":upper,"affirm_foil_hold":int((~false[affirmed]).sum()),
            "stale_detected":int((~false[~affirmed]).sum()),"corrected_current_false_hold":int((~allow[~affirmed]).sum()),
            "affirm_pair":int((allow&~false&affirmed).sum()),"correction_pair":int((allow&~false&~affirmed).sum()),
            "rank_both_types":int((score[np.arange(n),expected]>score[np.arange(n),1-expected]).sum()),
            "rank_ties":int((score[:,0]==score[:,1]).sum())}
    return result, ~false[~affirmed]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--scores",type=Path,required=True)
    parser.add_argument("--keys",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    groups=collect(args.inputs,args.scores,args.keys)
    assert [len(groups[g]) for g in groups]==[200,120,320,183]
    matrices={g:np.array([r["x"] for r in rows]) for g,rows in groups.items()}
    y=np.array([[int(j==r["expected"]) for j in (0,1)] for r in groups["fit"]]).ravel()
    variants={"likelihood":[0],"normalized":[0,1,2],"last_added":[0,1,2,3],"early_added":[0,1,2,4],"sign":[]}
    holds={};report={"main_test":{},"external":{},"calibration":{}}
    for name,cols in variants.items():
        score={}
        if cols:
            pipeline=make_pipeline(StandardScaler(),LogisticRegression(C=1,random_state=17,max_iter=500))
            matrix=lambda g:matrices[g][:,:,cols].reshape(-1,len(cols))
            pipeline.fit(matrix("fit"),y)
            for g in ("calibration","test","external"):
                score[g]=pipeline.predict_proba(matrix(g))[:,1].reshape(-1,2)
            threshold=min(score["calibration"][i,r["expected"]] for i,r in enumerate(groups["calibration"]) if r["affirm"])
        else:
            score={g:matrices[g][:,:,3] for g in groups}
            threshold=0.
        for g,outname in [("calibration","calibration"),("test","main_test"),("external","external")]:
            stats,detected=summarize(score[g],threshold,groups[g])
            early=np.array([r["early"] for r in groups[g]])
            if early.any():
                stats["available_earlier_control"]=summarize(score[g][early],threshold,[r for r in groups[g] if r["early"]])[0]
            report[outname][name]=stats
            holds[g,name]=detected
    for g,outname in [("test","main_test"),("external","external")]:
        d=holds[g,"last_added"].astype(int)-holds[g,"normalized"].astype(int)
        delta=float(d.mean())
        ci=np.quantile(np.random.default_rng(17).choice(d,size=(10000,len(d))).mean(1),[.025,.975]).tolist()
        report[outname]["registered_contrast"]={"delta_stale_recall":delta,"ci95":ci,"fixed":int((d==1).sum()),
            "lost":int((d==-1).sum()),"passes":bool(delta>=.05 and ci[0]>0 and report[outname]["last_added"]["upper_onesided_95_affirm_frr"]<=.03)}
        rows=groups[g]
        signal={}
        for affirm,kind in [(False,"correction"),(True,"affirmation")]:
            selected=[i for i,r in enumerate(rows) if r["affirm"]==affirm]
            right=np.array([matrices[g][i,rows[i]["expected"],3] for i in selected])
            wrong=np.array([matrices[g][i,1-rows[i]["expected"],3] for i in selected])
            signal[kind]={"n":len(right),"mean_delta_valid":float(right.mean()),"mean_delta_invalid":float(wrong.mean()),
                "valid_positive":int((right>0).sum()),"invalid_negative":int((wrong<0).sum()),"valid_zero":int((right==0).sum()),
                "invalid_zero":int((wrong==0).sum()),"valid_higher":int((right>wrong).sum()),"ties":int((right==wrong).sum())}
        report[outname]["source_effect"]=signal
    args.output.write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
