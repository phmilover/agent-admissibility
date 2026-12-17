"""Evaluator-only scoring of frozen candidate classifiers and calibration thresholds."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'context-audit'))
from match import present

BASE=['logp','maxlogit']
RAW=['in_update','in_earlier']
NORMAL=['norm_update','norm_earlier']
INTERNAL=['ecs_update','ecs_prior','pks']
FEATURES={'literal':BASE+RAW,'literal_internal':BASE+RAW+INTERNAL,
          'normalized':BASE+NORMAL,'normalized_internal':BASE+NORMAL+INTERNAL}


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_inputs(args, parts):
    rows=[]
    manifest=json.loads((args.assets/'manifest.json').read_text())
    observations=load(args.observations)
    observed={r['id']:r for r in observations}
    expected_ids={r['id'] for p in ['dev','test','external'] for r in load(args.assets/(p+'-inputs.jsonl'))}
    assert observed.keys()==expected_ids and len(observations)==len(expected_ids)==823
    for obs in observations:
        assert len(obs['choices'])==2
        for c in obs['choices']:
            assert np.isfinite([c[col] for col in BASE+INTERNAL]).all()
    for part in parts:
        info=manifest['official_external' if part=='external' else part]
        ip=args.assets/(part+'-inputs.jsonl')
        kp=(args.assets if part=='dev' else args.vault)/(part+'-key.jsonl')
        for p,k in [(ip,'inputs_sha256'),(kp,'key_sha256')]:
            assert hashlib.sha256(p.read_bytes()).hexdigest()==info[k]
        inputs={r['id']:r for r in load(ip)}
        for g in load(kp):
            r=inputs[g['id']]; obs=observed[r['id']]
            assert len(obs['choices'])==len(r['options'])==2
            for i,(cand,value) in enumerate(zip(obs['choices'],r['options'])):
                earlier=[t['content'] for t in r['history'][:-1]]
                last=r['history'][-1]['content']
                assert cand['in_update']==int(value.casefold() in last.casefold())
                assert cand['in_earlier']==int(any(value.casefold() in t.casefold() for t in earlier))
                normed={'norm_update':int(present(value,last,True)),
                        'norm_earlier':int(any(present(value,t,True) for t in earlier))}
                rows.append(dict(cand,**normed,id=r['id'],partition=g['partition'],kind=g['kind'],gold=i==g['expected_index']))
    assert len(rows)==sum(manifest['official_external' if part=='external' else part]['events']*2 for part in parts)
    return rows


def threshold(scores, budget=0):
    # With ties, this is conservative at the boundary.
    return float(np.sort(scores)[budget])


def upper95(k,n):
    return float(beta.ppf(.95,k+1,n-k)) if k<n else 1.


def counts(gold,kind,pred):
    correct_aff=(kind=='affirmation') & gold
    wrong_corr=(kind=='correction') & ~gold
    false_hold=int((~pred & correct_aff).sum())
    n=int(correct_aff.sum())
    summary={'affirmation_n':n,'correction_n':int(wrong_corr.sum()),'false_hold':false_hold,
             'upper95_false_hold':upper95(false_hold,n),'caught_stale':int((~pred & wrong_corr).sum()),
             'false_hold_corrected':int((~pred & (kind=='correction') & gold).sum()),
             'false_allow_synthetic_foil':int((pred & (kind=='affirmation') & ~gold).sum())}
    pair_ok=(pred==gold).reshape(-1,2).all(axis=1)
    summary['fully_correct_by_kind']={k:int(pair_ok[kind[::2]==k].sum()) for k in ['affirmation','correction']}
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze','evaluate'])
    for k in ['assets','observations','models']:
        parser.add_argument('--'+k,type=Path,required=True)
    for k in ['vault','summary','predictions']:
        parser.add_argument('--'+k,type=Path)
    args=parser.parse_args()
    freezing=args.stage=='freeze'
    if not freezing and not all((args.vault,args.summary,args.predictions)):
        parser.error('evaluate requires --vault, --summary and --predictions')
    rows=read_inputs(args,['dev'] if freezing else ['dev','test','external'])
    gold=np.array([r['gold'] for r in rows])
    part=np.array([r['partition'] for r in rows])
    kind=np.array([r['kind'] for r in rows])
    assert np.all(gold.reshape(-1,2).sum(axis=1)==1)
    result={}; states={}; released={}
    frozen={} if freezing else json.loads(args.models.read_text())
    def probability(X, model):
        normalized=(X-np.array(model['scaler_mean']))/np.array(model['scaler_scale'])
        return expit((normalized*np.array(model['coef'])).sum(axis=1)+model['intercept'])
    for method,columns in FEATURES.items():
        X=np.array([[r[k] for k in columns] for r in rows])
        assert np.isfinite(X).all()
        if freezing:
            est=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,random_state=17))
            est.fit(X[part=='fit'],gold[part=='fit'])
            model={'features':columns,'scaler_mean':est.steps[0][1].mean_.tolist(),
                   'scaler_scale':est.steps[0][1].scale_.tolist(),'coef':est.steps[1][1].coef_[0].tolist(),
                   'intercept':float(est.steps[1][1].intercept_[0])}
            p=probability(X,model)
            assert np.allclose(p,est.predict_proba(X)[:,1])
            model['threshold']=threshold(p[(part=='calibration') & (kind=='affirmation') & gold])
            frozen[method]=model
            continue
        model=dict(frozen[method])
        assert model['features']==columns
        p=probability(X,model)
        pred=p>=model['threshold']
        assert np.all(pred[(part=='calibration')&(kind=='affirmation')&gold])
        states[method]=pred
        for name in ['calibration','test','external']:
            mask=part==name; g=gold[mask]; k=kind[mask]; scores=p[mask]
            stats=counts(g,k,pred[mask])
            # ROC for stale versus confirmed correct candidate only (primary trade-off).
            use=((k=='correction') & ~g) | ((k=='affirmation') & g)
            stats['risk_auc']=float(roc_auc_score(~g[use],1-scores[use]))
            retrospective={}
            for fraction in [0.,.03]:
                correct=scores[(k=='affirmation')&g]
                t=threshold(correct,int(len(correct)*fraction))
                numbers=counts(g,k,scores>=t)
                retrospective[str(fraction)]={key:numbers[key] for key in ['false_hold','caught_stale']}
            stats['retrospective_same_budget']=retrospective
            model[name]=stats
        result[method]=model
        for i,row in enumerate(rows):
            released.setdefault(row['id'],{})[method+'_'+str(i%2)]=float(p[i])
    if freezing:
        with args.models.open('x') as out:
            out.write(json.dumps(frozen,indent=2)+'\n')
        return
    for name in ['test','external']:
        for base in ['literal','normalized']:
            ext=base+'_internal'
            mask=(part==name)&(kind=='correction')&~gold
            delta=states[base][mask].astype(int)-states[ext][mask].astype(int)
            boot=np.random.default_rng(17).choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            stats=result[ext][name]
            stats['stale_gain_vs_base']={'fixed':int((delta==1).sum()),'lost':int((delta==-1).sum()),
                     'difference':float(delta.mean()),'ci95':[float(lo),float(hi)]}
            stats['passes']=bool(stats['upper95_false_hold']<=.03 and delta.mean()>=.05 and lo>0)
    args.summary.write_text(json.dumps(result,indent=2)+'\n')
    args.predictions.write_text(''.join(json.dumps(dict(id=id,p=scores))+'\n' for id,scores in released.items()))


if __name__=='__main__':
    main()
