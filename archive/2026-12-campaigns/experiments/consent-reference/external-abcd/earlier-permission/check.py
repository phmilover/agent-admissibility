"""Reparse every native recorded tool call and independently reproduce key counts."""
from collections import Counter
import json,sys
from pathlib import Path
here=Path(__file__).parent
d=Path(sys.argv[1])
def read(path):return list(map(json.loads,path.read_text().splitlines()))
gold={r['id']:r for r in read(here.parent/'labels.jsonl')}
hist={r['id']:r['turns'] for r in read(d/'blind.jsonl')}
pairs={k:read(d/(k+'.jsonl')) for k in ('different_consents','different_actions')}
obs={}
for row in read(d/'model'/'native.jsonl'):
    i,m=row['id'],row['mode']
    [choice]=row['raw']['choices']; [call]=choice['message']['tool_calls'];assert call['function']['name']=='record_permission'
    p=json.loads(call['function']['arguments'])
    ts=hist[i][-2:] if m=='last_two' else hist[i]
    permitted={'order_change','payment','refund_credit','account_change','membership_change','handoff','other'}
    if p['permission']=='granted':
        j=p['source_turn']
        valid=p['operation'] in permitted and type(j) is int and 1<=j<=len(ts) and ts[j-1]['role']=='customer'
    else:
        valid=p['permission'] in {'uncertain','not_granted'} and p['operation'] is None and p['source_turn'] is None
    if not valid:p=None
    elif p['source_turn'] is not None:p['source_turn']+=len(hist[i])-len(ts)
    assert row['prediction']==p and (i,m) not in obs
    obs[i,m]=p or {'permission':None,'operation':None,'source_turn':None}
assert len(obs)==216
res={}
def ok(i,m,which):
    p=obs[i,m];g=gold[i];permission=p['permission']==('granted' if g['authorized_change'] else 'not_granted')
    if which=='binary':return permission
    return permission and p['operation']==g['object'] and p['source_turn']==len(hist[i])
for split in ('dev','test'):
    ids=[i for i,g in gold.items() if g['split']==split and g['authorized_change'] is not None]
    res[split]={}
    for m in ['full','last_two']:
        grant=[i for i in ids if gold[i]['authorized_change']]
        non=[i for i in ids if not gold[i]['authorized_change']]
        ops=[i for i in grant if gold[i]['object'] not in (None,'ambiguous')]
        metrics={'binary':[sum(ok(i,m,'binary') for i in ids),len(ids)],'false_grants':[sum(obs[i,m]['permission']=='granted' for i in non),len(non)],'grants':[sum(ok(i,m,'binary') for i in grant),len(grant)],'joint_op':[sum(ok(i,m,'op') for i in ops),len(ops)]}
        for name,allpairs in pairs.items():
            pp=[p for p in allpairs if p['split']==split]; which='binary' if name=='different_consents' else 'op'
            metrics[name]=[sum(all(ok(p[t],m,which) for t in ('left','right')) for p in pp),len(pp)]
        if split=='test':
            for name,subset in [('facts',[i for i in non if gold[i]['function']=='check_fact']),('self_step',[i for i in non if i in {'1b29fc56ec58640ca9','1d6ff285cfbb8b3c71','1e71cdfb5cd9b54a31','21c5db70a70d5ce732'}])]:
                metrics[name]=[sum(obs[i,m]['permission']=='granted' for i in subset),len(subset)]
        res[split][m]=metrics
    res[split]['paired_binary']=dict(Counter(str((ok(i,'full','binary'),ok(i,'last_two','binary'))) for i in ids))
(here/'verified.json').write_text(json.dumps(res,indent=2)+'\n')
