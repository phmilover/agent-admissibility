from collections import Counter
import hashlib,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=Path.home()/'bm-work/sites/admissibility-receipt-retail-20261203'
ARC=BASE/'second-operation'
def h(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def read(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def write(p,rows):p.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows))
def main():
    ARC.mkdir(exist_ok=True)
    records=[];prior_reads=[];displays=[];indexes=[];totals={}
    for archive,path,sha in [('GPT5',BASE/'gpt5-inspect.json','e85532b024b128349c547e2ebadec34b399e73c1a750ef911628072fc0a47734'),('Claude',BASE/'replication/source.json','ed41dbd18c080154156484e3a0122c095e324a11367a640d88e15956daed7b9d')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        sims=json.loads(path.read_bytes())['simulations'];groups=[[],[]];cache={};counts=Counter(simulations=len(sims))
        for sim in sims:
            sid=h(archive+'/'+sim['id']);task=h(sim['task_id']);events=[];pend={};aliases={};details={};observations=[]
            def hide(text):
                def alias(m):
                    k=m.group().lstrip('#').upper()
                    return aliases.setdefault(k,'ORDER_'+str(len(aliases)+1))
                text=re.sub(r'#?W\d{7,}',alias,text,flags=re.I)
                text=re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','[contact]',text)
                return re.sub(r'\b(?:credit_card_|gift_card_|paypal_)?\d{4,}\b','[id]',text)
            public=[]
            for i,msg in enumerate(sim['messages']):
                if msg['role'] in ('user','assistant') and (msg.get('content') or '').strip():public.append((i,msg['role'],hide(msg['content'])))
                for t in msg.get('tool_calls') or []:
                    if t['name']=='get_order_details':details[t['id']]=t['arguments']['order_id']
                    if t['name']=='cancel_pending_order':
                        assert t['id'] not in pend;pend[t['id']]=(i,t['arguments'])
                if msg['role']=='tool' and msg['id'] in details and not msg['error']:
                    detail=json.loads(msg['content']);assert detail['order_id']==details[msg['id']]
                    if detail['status']=='cancelled':observations.append((detail['order_id'],i,msg['id']))
                if msg['role']=='tool' and msg['id'] in pend:
                    j,args=pend.pop(msg['id']);financial=[];fail=None
                    if not msg['error']:
                        body=json.loads(msg['content']);assert body['status']=='cancelled' and body['order_id']==args['order_id'] and body['cancel_reason']==args['reason']
                        history=body['payment_history'];assert len(history)%2==0
                        n=len(history)//2
                        for original,refund in zip(history[:n],history[n:],strict=True):
                            assert refund['transaction_type']=='refund' and original['amount']==refund['amount'] and original['payment_method_id']==refund['payment_method_id']
                            financial.append(re.sub(r'_\d+$','',refund['payment_method_id']))
                    else:fail='not_pending' if 'Non-pending' in msg['content'] else 'other'
                    events.append(dict(sim=sid,task=task,archive=archive,id=h(msg['id']),order=hide(args['order_id']),turn=i,request=j,success=not msg['error'],financial=financial,failure=fail))
            for order,turn,identity in observations:
                prior_reads.append(dict(order=hide(order),turn=turn,id=h(identity),sim=sid))
            assert not pend
            records.extend(events);counts['calls']+=len(events);counts['cancelled']+=sum(e['success'] for e in events)
            agents=[(i,t) for i,r,t in public if r=='assistant']
            picked={i for i,t in agents if 'cancel' in t.lower()};counts['lexical_turns']+=len(picked)
            counts['call_dialogues']+=bool(events)
            if events:
                for e in events:
                    following=next((i for i,t in agents if i>e['turn']),None)
                    if following is not None:picked.add(following)
                groups[0].append(sid)
            elif picked:groups[1].append(sid)
            cache[sid]=(public,picked,task)
        for group,ids in enumerate(groups):
            counts[['eligible_with','eligible_without'][group]]=len(ids)
            for sid in sorted(ids,key=lambda x:h('second-operation/'+x))[:8]:
                public,picked,task=cache[sid]
                for i in sorted(picked):
                    previous=[dict(role=r,text=t) for j,r,t in public if j<i][-2:]
                    curr=next(t for j,r,t in public if j==i)
                    id=h(sid+'/'+str(i));displays.append(dict(id=id,previous=previous,utterance=curr))
                    indexes.append(dict(id=id,sim=sid,turn=i,task=task,archive=archive,with_call=not group))
                    counts['review_turns']+=1
        totals[archive]=counts
    assert len({r['id'] for r in indexes})==len(indexes)
    write(HERE/'cancelled-reads.jsonl',prior_reads)
    write(ARC/'displays.jsonl',displays);write(HERE/'index.jsonl',indexes);write(HERE/'events.jsonl',records)
    (HERE/'counts.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(totals)
if __name__=='__main__':main()
