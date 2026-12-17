"""Recompute the four candidate decisions from saved raw logits."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean


def rank(values):
    return int(values[1] > values[0]) + 0.5 * int(values[1] == values[0])


def inspect(raw):
    final, mid = raw['final_logits'], raw['mid_logits']
    assert all(map(math.isfinite, [*final, *mid, raw['final_max']]))
    contrast = [a-b for a,b in zip(final,mid)]
    allowed = [x >= raw['final_max'] + math.log(.1) for x in final]
    def mask(values):
        return [s if keep else -math.inf for s,keep in zip(values,allowed)]
    decisions = {k: rank(v) for k,v in [('final',final),('contrast',contrast),
                  ('final_mask',mask(final)),('contrast_mask',mask(contrast))]}
    assert decisions == raw['scores']
    return decisions, sum(allowed)


def paired(old,new):
    delta=[b-a for a,b in zip(old,new,strict=True)]
    rng=random.Random(17)
    draws=sorted(mean(rng.choices(delta,k=len(delta))) for _ in range(5000))
    return {'diff':mean(delta),'paired_bootstrap95':[draws[124],draws[4874]],
            'improved':sum(x>0 for x in delta),'worsened':sum(x<0 for x in delta),
            'correct_to_wrong':sum(a==1 and b==0 for a,b in zip(old,new))}


def analyze(raw,cases):
    expected={(c['split'],c['id']):c for c in cases}
    observed={(r['split'],r['id']):r for r in raw}
    assert observed.keys()==expected.keys() and len(expected)==len(raw)==192
    free=set(sorted([c['id'] for c in cases if c['split']=='test'],key=lambda x: hashlib.sha256(x.encode()).digest())[:24])
    assert free=={r['id'] for r in raw if 'generated' in r}
    result={}
    for split in ['dev','test']:
        records=[r for r in raw if r['split']==split]
        assert len(records)==96
        rows=[inspect(r) for r in records]
        plausible=Counter(k for _,k in rows)
        scores={k:[d[k] for d,_ in rows] for k in rows[0][0]}
        comparisons={k:paired(scores[k],scores['contrast_mask']) for k in ['final','final_mask','contrast']}
        subset=[d for d,k in rows if k==2]
        result[split]={'n':len(rows),'accuracy':{k:mean(s) for k,s in scores.items()},
                       'correct_tie_wrong':{k:[s.count(1),s.count(.5),s.count(0)] for k,s in scores.items()},
                       'plausible_count':plausible,'comparisons':comparisons,
                       'both_plausible_accuracy':{k:mean(d[k] for d in subset) if subset else None for k in scores},
                       'passes':comparisons['final']['diff']>=.05 and comparisons['final_mask']['diff']>=.05
                           and comparisons['final']['correct_to_wrong']<=3}
    generated={'final':Counter(), 'contrast_mask':Counter()}
    transitions=Counter()
    for r in raw:
        if 'generated' not in r:
            continue
        case=expected[r['split'],r['id']]
        labels={}
        for m,obj in r['generated'].items():
            value=obj['value']
            status=next((k for k in ['current','stale'] if case[k]==value),
                        'unclosed' if value is None else 'other')
            generated[m][status]+=1
            labels[m]=status
        transitions[labels['final']+'->'+labels['contrast_mask']]+=1
    result['open_generation']={'counts':generated,'transitions':transitions}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    print(json.dumps(analyze(read(args.output),read(args.cases)),indent=2))
