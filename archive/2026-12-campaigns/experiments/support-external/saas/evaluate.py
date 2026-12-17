"""Measure label and source utility on all independently agreed external records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np


def bootstrap(delta):
    a=np.asarray(delta)
    if not len(a):return None
    samples=np.random.default_rng(20261203).choice(a,size=(10000,len(a))).mean(axis=1)
    return dict(n=len(a),difference=float(a.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())


def evaluate(raw, key):
    observations={(r['id'],r['mode']):r for r in raw}
    if len(observations)!=len(raw) or set(observations)!={(k,m) for k in key for m in 'AB'}:
        raise ValueError('incomplete paired model cohort')
    reports={}
    for f,base in [('resolution','not_stated'),('handoff','none')]:
        counts={m:Counter() for m in 'AB'}
        matrix={m:defaultdict(Counter) for m in 'AB'}
        sources=Counter();delta=[]; transitions=Counter()
        for k,r in key.items():
            label=r[f]
            if label is None:continue
            correct=[]
            for m in 'AB':
                row=observations[k,m];p=row.get('prediction') or {};value=p.get(f)
                counts[m]['eligible']+=1
                counts[m]['comparator_correct']+=int(base==label)
                counts[m]['valid']+=int(value is not None)
                counts[m]['correct']+=int(value==label)
                matrix[m][label][value or 'invalid']+=1
                correct.append(value==label)
            delta.append(int(correct[1])-int(correct[0]))
            if correct[0]!=correct[1]:transitions['improved' if correct[1] else 'regressed']+=1
            expected_turn=r[f+'_turn'];p=observations[k,'B'].get('prediction') or {}
            got=p.get(f+'_turn')
            if expected_turn is not None:
                sources['strict_turn_eligible']+=1
                sources['turn_matched']+=int(got==expected_turn)
                sources['strict_turn_label_right']+=int(correct[1])
                sources['label_and_turn_matched']+=int(got==expected_turn and correct[1])
            elif label in ('none','not_stated','ambiguous'):
                sources['no_source_expected']+=1
                sources['spurious_source']+=int(got is not None)
                sources['no_source_and_label_correct']+=int(got is None and correct[1])
        reports[f]=dict(modes=counts,confusions=matrix,paired=bootstrap(delta),transitions=transitions,B_sources=sources)
    return dict(status_by_mode={m:Counter(r['status'] for r in raw if r['mode']==m) for m in 'AB'},fields=reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('native',type=Path);p.add_argument('key',type=Path)
    opt=p.parse_args()
    raw=list(map(json.loads,opt.native.open()));key={r['id']:r for r in map(json.loads,opt.key.open())}
    print(json.dumps(evaluate(raw,key),indent=2,ensure_ascii=False))
