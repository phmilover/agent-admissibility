"""Reproduce the two fixed classifiers and locate pairs newly caught by attribution."""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit import HERE, DATA, load

TURN = HERE.parent / 'turn-attribution'
sys.path.insert(0,str(TURN))
from evaluate import collect, summarize

labels = load(DATA / 'released-verdicts.jsonl')
temporal = load(HERE / 'rows.jsonl')
with tempfile.TemporaryDirectory() as d:
    for split in ('dev','test','external'):
        cohort = load(DATA/f'{split}-inputs.jsonl')
        keys = [dict(labels[k],partition=labels[k]['cohort']) for k in cohort]
        (Path(d)/f'{split}-key.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in keys))
    groups = collect(DATA,TURN,Path(d))
metrics = json.loads((TURN/'metrics.json').read_text())
decisions = {}
for name,cols in [('normalized',[0,1,2]), ('last_added',[0,1,2,3])]:
    def X(group):
        return np.array([r['x'] for r in groups[group]])[:,:,cols].reshape(-1,len(cols))
    fit = make_pipeline(StandardScaler(), LogisticRegression(C=1,random_state=17,max_iter=500))
    fit.fit(X('fit'), [int(i==r['expected']) for r in groups['fit'] for i in range(2)])
    for group in ('calibration','test','external'):
        rows = groups[group]
        p = fit.predict_proba(X(group))[:,1].reshape(-1,2)
        if group=='calibration':
            threshold = min(p[i,r['expected']] for i,r in enumerate(rows) if r['affirm'])
        prior = metrics['main_test' if group=='test' else group][name]
        summary,_ = summarize(p,threshold,rows)
        assert all(abs(prior[k]-v)<1e-4 for k,v in summary.items()), (group,name,summary,prior)
        for i,r in enumerate(rows):
            if not r['affirm'] and group != 'calibration':
                decisions.setdefault(r['id'],{'split':group})[name] = bool(p[i,1-r['expected']]<threshold)
result = []
for k,r in decisions.items():
    if r['normalized'] != r['last_added']:
        t = temporal.get(k)
        result.append(dict(id=k,**r, temporal=t and t['group'], parser_right=t and t['union']==t['gold']))
(HERE/'threshold-overlap.json').write_text(json.dumps(result, indent=2)+'\n')
