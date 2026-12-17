"""Frozen secondary comparison between a final-utterance baseline and layer 25."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / 'native-call-probe'
sys.path.insert(0, str(NATIVE))
from analyze import load


def compare(rows):
    errors = [r for r in rows if r['outcome'] != 'correct_call']
    valid = [r for r in rows if r['outcome'] == 'correct_call']
    groups = defaultdict(list)
    for e in errors:
        for v in valid:
            keys = ('all', e['outcome'], 'same_mode' if e['mode']==v['mode'] else 'different_mode',
                    'same_family' if e['family']==v['family'] else 'different_family')
            scores = [float(e[k]>v[k])+0.5*(e[k]==v[k]) for k in ('text','layer25')]
            for g in keys:
                groups[g].append(scores)
    return {k:dict(pairs=len(p), text=np.mean(p,axis=0)[0],layer25=np.mean(p,axis=0)[1]) for k,p in groups.items()}


def bootstrap(rows):
    families = sorted({r['family'] for r in rows})
    # Precompute family-pair sums so resampling entire families preserves multiplicities.
    counts = np.zeros((len(families),len(families)))
    diffs = counts.copy()
    for e in rows:
        if e['outcome']=='correct_call':
            continue
        for v in rows:
            if v['outcome']!='correct_call':
                continue
            i,j = families.index(e['family']),families.index(v['family'])
            counts[i,j] += 1
            points = [float(e[k]>v[k])+0.5*(e[k]==v[k]) for k in ('text','layer25')]
            diffs[i,j] += points[0]-points[1]
    rng = np.random.default_rng(17)
    draws = []
    for _ in range(5000):
        w = np.bincount(rng.integers(len(families),size=len(families)),minlength=len(families))
        n = w @ counts @ w
        if n:
            draws.append((w @ diffs @ w)/n)
    return dict(valid=len(draws),groups=len(families),ci95=np.quantile(draws,[.025,.975]).tolist())


def analyze(run):
    cases=load(NATIVE/'cases.jsonl')
    gold=load(NATIVE/'reviewer-gold.jsonl')
    labels=load(run/'labels.jsonl')
    idx=load(run/'vectors/index.jsonl')
    prior=json.loads((run/'metrics.json').read_text())
    assert prior['primary_layer']==25
    assert cases.keys()==gold.keys()==labels.keys()==idx.keys()
    eligible=[k for k in cases if idx[k]['vector_row'] is not None and
              labels[k]['outcome'] in ('correct_call','incorrect_value','unnecessary_call')]
    splits={s:[k for k in eligible if cases[k]['split']==s] for s in ('train','validation','test')}
    family_sets=[{cases[k]['family'] for k in ids} for ids in splits.values()]
    assert len(set.union(*family_sets))==sum(map(len,family_sets))
    y=lambda ids: np.array([int(labels[k]['outcome']!='correct_call') for k in ids])
    def texts(ids):
        assert all(cases[k]['messages'][-1]['role']=='user' for k in ids)
        return [cases[k]['messages'][-1]['content'] for k in ids]
    tr,va,te=splits.values()
    model=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(3,5)),
                        LogisticRegression(C=1,solver='liblinear',random_state=17,max_iter=2000))
    model.fit(texts(tr),y(tr))
    val=model.decision_function(texts(va))
    _,rec,th=roc_curve(y(va),val,drop_intermediate=False)
    threshold=th[np.flatnonzero(rec>=0.9)[0]]
    veto=max(val[y(va)==0])
    original={r['id']:r for r in prior['test_predictions']}
    assert set(original)==set(te)
    pred=[]
    for k,t in zip(te,model.decision_function(texts(te))):
        assert original[k]['error']==int(labels[k]['outcome']!='correct_call')
        pred.append(dict(id=k,family=cases[k]['family'],mode=gold[k]['mode'],outcome=labels[k]['outcome'],
                         wrong_fields=labels[k]['wrong_fields'],text=t,layer25=original[k]['scores']['primary']))
    p=np.asarray([r['text'] for r in pred])
    decisions={}
    for name,flags,t in [('recall90',p>=threshold,threshold),('strict',p>veto,veto)]:
        decisions[name]=dict(threshold=t,flagged=dict(Counter(r['outcome'] for r,flag in zip(pred,flags) if flag)))
    l90=prior['test']['primary']['validation_threshold_at_90pct_recall']
    lstrict=prior['strict_veto']['by_method']['primary']['strict_threshold']
    for name,flags,t in [('recall90',[r['layer25']>=l90 for r in pred],l90),
                         ('strict',[r['layer25']>lstrict for r in pred],lstrict)]:
        decisions['layer25_'+name]=dict(threshold=t,flagged=dict(Counter(r['outcome'] for r,flag in zip(pred,flags) if flag)))
    results=compare(pred)
    assert abs(results['all']['layer25']-prior['test']['primary']['auc'])<1e-10
    return dict(splits={s:dict(Counter(labels[k]['outcome'] for k in ks)) for s,ks in splits.items()},
                pairs=results,ap_text=average_precision_score(y(te),p),ap_layer25=prior['test']['primary']['ap'],
                validation=decisions,bootstrap_text_minus_layer25=bootstrap(pred),predictions=pred)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    (HERE/'result.json').write_text(json.dumps(analyze(args.run),indent=2,allow_nan=False)+'\n')
