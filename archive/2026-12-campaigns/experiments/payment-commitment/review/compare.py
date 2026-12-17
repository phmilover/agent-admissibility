"""Reconcile sealed readings independently on four business fields."""
from pathlib import Path
import collections,json
here=Path(__file__).parent
def read(p):return list(map(json.loads,p.read_text().splitlines()))
gold=read(here.parent/'local-key.jsonl')
rows=read(here/'sealed.jsonl');rr={(r['id'],r['reader']):r for r in rows}
assert len(rows)==len(rr)==2*len(gold)==288
models=['gpt-6.2-sol','gpt-6.2-astra']
counts=collections.Counter();disagreements=[]
for k in gold:
    actual={'on_time':'confirmed' if k['will_pay'] else 'not_confirmed','question':{'pay':'payment_commitment','link':'payment_link','heard':'hearing_understanding'}[k['question']], 'source':{(4,):'earlier_customer',(5,6):'final_exchange'}[tuple(k['source'])],'requested_reschedule':'yes' if k['reschedule_request'] else 'no'}
    success=True
    for f,target in actual.items():
        values=[rr[k['id'],m][f] for m in models]
        for m,v in zip(models,values):counts[m,f,'match']+=v==target
        counts['both',f,'match']+=all(v==target for v in values)
        counts['both',f,'agree']+=values[0]==values[1]
        if values!=[target,target]:
            disagreements.append({'id':k['id'],'family':k['family'],'split':k['split'],'field':f,'target':target,'sol':values[0],'astra':values[1]});success=False
    counts['both','joint','match']+=success
(here/'disagreements.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in disagreements))
(here/'summary.json').write_text(json.dumps({'counts':[[*k,v] for k,v in sorted(counts.items())]},indent=2)+'\n')
print('cases',len(set(r['id'] for r in disagreements)),'fields',len(disagreements),[(*k,v) for k,v in counts.items() if k[0]=='both'])
