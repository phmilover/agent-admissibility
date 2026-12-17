"""External evaluation against exhaustive multiset identifiability and the archived linked request."""
from collections import Counter,defaultdict
import json
from build import ARC,HERE,read

def naive(row):
    receipt=row['receipt'];claim=row['claim']
    if receipt['at']>=claim['at']:
        return 'unknown'
    if receipt['error']:
        return 'refuted'
    return 'supported' if (claim['old'],claim['new']) in zip(receipt['old'],receipt['new'],strict=True) else 'refuted'

def score():
    data={r['id']:r['input'] for r in read(ARC/'sakana/blind.jsonl')}
    key=read(ARC/'sakana/key.jsonl')
    pred={r['id']:r for r in read(HERE/'frozen/predictions.jsonl')}
    assert len(key)==len({r['id'] for r in key}) and set(pred)==set(data)=={r['id'] for r in key}
    agg=defaultdict(Counter)
    call_results=defaultdict(dict)
    for k in key:
        p=pred[k['id']];r=data[k['id']]
        prefix=k['arm']+'/'+k['mode']
        strata=['all','failed' if k['failure'] else ('multi' if k['mult'] else 'single')]
        for g in strata:
            c=agg[prefix+'/'+g]
            c['rows']+=1
            c['exact_verdict']+=p['verdict']==k['verdict']
            c['exact_source']+=p['evidence']==k['evidence']
            c['joint']+=p['verdict']==k['verdict'] and p['evidence']==k['evidence']
            c[k['verdict']+'_gold']+=1
            c[str(k['actual'])+'_'+p['verdict']]+=1
            c['zip_'+str(k['actual'])+'_'+naive(r)]+=1
        call_results[prefix].setdefault(k['call'],[]).append(p['verdict']==k['verdict'] and p['evidence']==k['evidence'])
    out=dict(counts=dict(calls=len({k['call'] for k in key}),tasks=len({k['task'] for k in key}),simulations=len({k['sim'] for k in key})),scores=agg,joint_all_claims={k:[sum(all(v) for v in m.values()),len(m)] for k,m in call_results.items()})
    (HERE/'scores.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(out['counts'],out['joint_all_claims'])
    for k,v in agg.items():
        if k.endswith('/all'):print(k,dict(v))
if __name__=='__main__':score()
