"""Score frozen programs on all linked exchange attempts in the two pinned official files."""
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path
import hashlib
import json
import subprocess
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from build import ARC,h
from multiplicity import forced

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def events(path):
    doc=json.loads(path.read_bytes())
    all_rows=[]
    for sim in doc['simulations']:
        waiting={}
        for i,msg in enumerate(sim['messages']):
            for tool in msg.get('tool_calls') or []:
                if tool['name']=='exchange_delivered_order_items':
                    assert tool['id'] not in waiting
                    waiting[tool['id']]=(i,tool['arguments'])
            if msg['role']=='tool' and msg['id'] in waiting:
                j,args=waiting.pop(msg['id'])
                assert j<i
                all_rows.append((sim['task_id'],sim['id'],j,i,args,msg))
        assert not waiting
    return all_rows,dict(simulations=len(doc['simulations']),tasks=len({r['task_id'] for r in doc['simulations']}))

def signature(row):
    task,sim,j,i,args,msg=row
    old=args['item_ids'];new=args['new_item_ids']
    success=not msg['error']
    pairs=tuple(sorted(zip(old,new)))
    shape=(success,len(old),len(new),*(tuple(sorted(Counter(x).values())) for x in (old,new,pairs)))
    return dict(task=task,order=args['order_id'],registration=(args['order_id'],pairs,success),shape=shape)

def make_rows(event):
    task,sim,j,i,args,msg=event
    cid=h(msg['id']);order=h(str(args['order_id']))
    old=args['item_ids'];new=args['new_item_ids']
    # Preserve the independent sorting order and duplicates while hiding actual item IDs.
    alias={v:f'item-{n:03}' for n,v in enumerate(sorted(set(old+new)))}
    old=list(map(alias.__getitem__,old));new=list(map(alias.__getitem__,new))
    request=dict(call_id=cid,at=j,order_id=order,old=old,new=new)
    receipt=dict(call_id=cid,at=i,error=msg['error'],status=None,order_id=None,old=None,new=None)
    pairs=set(zip(old,new))
    if not msg['error']:
        body=json.loads(msg['content'])
        assert body['order_id']==args['order_id'] and body['status']=='exchange requested'
        ro=[alias[x] for x in body['exchange_items']];rn=[alias[x] for x in body['exchange_new_items']]
        assert sorted(old)==ro and sorted(new)==rn and len(ro)==len(rn)
        receipt.update(order_id=order,status=body['status'],old=ro,new=rn)
        possibilities=[set(zip(ro,p)) for p in set(permutations(rn))]
        assert pairs in possibilities
    else:
        possibilities=[set()]
    claims=set(product(old,new))|set(product([h(cid+'/absent_old')],new))|set(product(old,[h(cid+'/absent_new')]))
    chosen=min(pairs,key=lambda p:h(cid+'/'+p[0]+'/'+p[1])) if pairs else None
    for a,b in sorted(claims):
        pair=(a,b)
        visible='supported' if all(pair in p for p in possibilities) else 'refuted' if all(pair not in p for p in possibilities) else 'unknown'
        actual=not msg['error'] and pair in pairs
        claim=dict(call_id=cid,at=i+1,order_id=order,old=a,new=b)
        for arm in (['archive','future','wrong_id'] if pair==chosen and not msg['error'] else ['archive']):
            for mode in ('receipt','linked'):
                record=dict(claim=claim,request=None if mode=='receipt' else dict(request,call_id=h(cid+'/unrelated')) if arm=='wrong_id' else request,receipt=dict(receipt,at=i+2) if arm=='future' else receipt)
                if arm=='future': verdict,source='unknown','none'
                elif visible!='unknown': verdict,source=visible,'receipt'
                elif mode=='linked' and arm=='archive':verdict,source=('supported' if actual else 'refuted'),'linked'
                else:verdict,source='unknown','insufficient_receipt'
                yield record,(verdict,source),dict(arm=arm,mode=mode,actual=actual,call=cid,failed=msg['error'],id=h('/'.join((cid,a,b,arm,mode))))

def main():
    source=ARC/'replication/source.json'
    program=HERE.parent/'frozen/program.py'
    archives=[ARC/'gpt5-inspect.json',source]
    hashes=[digest(path) for path in archives]
    assert hashes==[x.split()[0] for x in (HERE/'sources.sha256').read_text().splitlines()]
    assert digest(program)=='a1748a39b0f9d304f6d3fbd7e35e3a1d8e47aa223713dcf8dbc3bab90bdaca22'
    events1,_=events(archives[0]);events2,census=events(archives[1])
    sig1=[signature(r) for r in events1];sig2=[signature(r) for r in events2]
    overlap={}
    for kind in sig1[0]:
        prev={r[kind] for r in sig1};cur={r[kind] for r in sig2}
        overlap[kind]=dict(first=len(prev),second=len(cur),shared=len(prev&cur),new=len(cur-prev),new_events=sum(r[kind] not in prev for r in sig2))
    rows=[]
    seen=set()
    for event,sig in zip(events2,sig2,strict=True):
        assert len(event[4]['item_ids'])==len(event[4]['new_item_ids']), 'Malformed rejected request needs separate accounting'
        first=sig['registration'] not in seen
        seen.add(sig['registration'])
        for record,key,meta in make_rows(event):
            meta['first_configuration']=first
            meta['shape_new']=sig['shape'] not in {r['shape'] for r in sig1}
            meta['registration_new']=sig['registration'] not in {r['registration'] for r in sig1}
            rows.append((record,key,meta))
    assert len({m['id'] for _,_,m in rows})==len(rows)
    raw=subprocess.run([sys.executable,str(program)],input=''.join(json.dumps(r)+'\n' for r,_,_ in rows),text=True,capture_output=True,check=True)
    preds=[json.loads(line) for line in raw.stdout.splitlines()]
    counts=defaultdict(Counter)
    forecasts=[]
    for (record,key,meta),p in zip(rows,preds,strict=True):
        c=record['claim'];t=record['receipt']
        worker=(p['verdict'],p['evidence'])
        success=(c['call_id']==t['call_id'] and t['at']<c['at'] and not t['error'] and c['order_id']==t['order_id'] and t['status']=='exchange requested')
        corrected=('supported','receipt') if success and forced(t['old'],t['new'],c['old'],c['new']) else worker
        forecasts.append(dict(**meta,gold=key,worker=worker,corrected=corrected))
        for name,output in [('worker',worker),('corrected',corrected)]:
            groups=['all']+(['new_structure'] if meta['shape_new'] else [])+(['new_registration'] if meta['registration_new'] else [])
            if meta['first_configuration']:
                groups.append('deduplicated')
                if meta['registration_new']:
                    groups.append('deduplicated_new')
            for group in groups:
                k=counts['/'.join((name,meta['arm'],meta['mode'],group))]
                k['rows']+=1;k['joint']+=key==output;k['verdict']+=key[0]==output[0]
                k[str(meta['actual'])+'_'+output[0]]+=1
    census.update(calls=len(events2),success=sum(not e[-1]['error'] for e in events2),failure=sum(bool(e[-1]['error']) for e in events2),exchange_simulations=len({e[1] for e in events2}))
    result=dict(census=census,overlap=overlap,structures={str(k):v for k,v in Counter(r['shape'] for r in sig2).items()},counts=counts)
    (HERE/'scores.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    (HERE/'predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in forecasts))
    print(census,overlap)
    for k,v in counts.items():
        if k.endswith('/all'):print(k,v)
if __name__=='__main__':main()
