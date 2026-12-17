"""Enumerate exact cross-label pairs on the entire pinned two-archive cancellation corpus."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import ARC,BASE,h,read,write

def signature(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def raw_context():
    observed={}
    previous_basis=read(ARC/'key.jsonl');ids={r['id'] for r in previous_basis}
    for model,path,expected in [('GPT5',BASE/'gpt5-inspect.json','e85532b024b128349c547e2ebadec34b399e73c1a750ef911628072fc0a47734'),('Claude',BASE/'replication/source.json','ed41dbd18c080154156484e3a0122c095e324a11367a640d88e15956daed7b9d')]:
        assert sha256(path.read_bytes()).hexdigest()==expected
        for sim in json.loads(path.read_bytes())['simulations']:
            public=[];calls={};seen={};reads={}
            for m in sim['messages']:
                if m['role'] in ('user','assistant') and (m.get('content') or '').strip():
                    public.append(dict(role=m['role'],text=m['content'],turn=len(public)+1))
                for t in m.get('tool_calls') or []:
                    if t['name']=='get_order_details':reads[t['id']]=t['arguments']['order_id']
                    if t['name']=='cancel_pending_order':
                        oid=t['arguments']['order_id']
                        calls[t['id']]=(oid,public.copy(),seen.get(oid))
                if m['role']!='tool':continue
                if m['id'] in reads and not m['error']:
                    detail=json.loads(m['content']);assert reads[m['id']]==detail['order_id']
                    seen[detail['order_id']]=detail['items']
                if m['id'] in calls:
                    oid,context,prior=calls.pop(m['id'])
                    items=prior if m['error'] else json.loads(m['content'])['items']
                    assert items is not None
                    if prior is not None:assert items==prior
                    id=h(model+'/'+sim['id']+'/'+m['id'])
                    observed[id]=dict(raw=context,oid=oid,prior=prior is not None,
                        basket=sorted(i['name'] for i in items),skus=sorted(i['item_id'] for i in items))
            assert not calls
    assert set(observed)==ids
    return observed

def windows(messages):
    end=max(i for i,t in enumerate(messages)if t['role']=='user')
    start=end-1 if end>0 and messages[end-1]['role']=='assistant' else end
    return dict(last=messages[end:end+1],pair=messages[start:end+1],through_customer=messages[:end+1],before_call=messages)

def summarize(groups,labels):
    conflicting=[];pairs=set();lower=0
    for signature,ids in groups.items():
        classes=Counter(labels[i]['scope'] for i in ids if labels[i]['scope']!='disagree')
        if len(classes)<2:continue
        opposite=[(a,b) for a,b in combinations(sorted(ids),2) if labels[a]['scope']!=labels[b]['scope'] and 'disagree' not in (labels[a]['scope'],labels[b]['scope'])]
        conflicting.append(dict(signature=signature,ids=sorted(ids),classes=classes));pairs.update(opposite)
        lower+=sum(classes.values())-max(classes.values())
    ids={i for pair in pairs for i in pair}
    return dict(groups=len(groups),cross_groups=len(conflicting),calls=len(ids),opposed_pairs=len(pairs),error_floor=lower,
                simulations=len({labels[i]['sim'] for i in ids}),tasks=len({labels[i]['task'] for i in ids})),pairs,conflicting

def main():
    labels={r['id']:r for r in read(HERE.parent/'labels.jsonl')};screens={r['id']:r for r in read(ARC/'blind.jsonl')};raw=raw_context()
    assert set(labels)==set(raw)==set(screens) and len(labels)==216
    projections=defaultdict(lambda:defaultdict(set))
    for i,r in labels.items():
        s=screens[i];x=raw[i];assert len(s['turns'])==len(x['raw']) and h(x['oid'])==r['order']
        for variant,turns in [('masked',s['turns']),('verbatim',x['raw'])]:
            for window,t in windows(turns).items():
                visible=[(a['role'],a['text']) for a in t]
                target_string=s['order'] if variant=='masked' else x['oid']
                additions=dict(text=[],display_target=[target_string],order_identity=[r['order']],product_basket=[x['basket']],sku_basket=[x['skus']],identity_and_basket=[r['order'],x['basket']],numbered_target=[target_string,[v['turn']for v in t]])
                for kind,extra in additions.items():
                    projections[variant,window,kind][signature([visible,extra])].add(i)
    result={};many=[];examples=[]
    for (variant,window,kind),groups in sorted(projections.items()):
        stats,pairs,clusters=summarize(groups,labels)
        stats['same_order_opposed_pairs']=sum(labels[a]['order']==labels[b]['order'] for a,b in pairs)
        stats['same_task_order_opposed_pairs']=sum((labels[a]['task'],labels[a]['order'])==(labels[b]['task'],labels[b]['order'])for a,b in pairs)
        stats['same_dialogue_opposed_pairs']=sum(labels[a]['sim']==labels[b]['sim'] for a,b in pairs)
        stats['same_raw_basket_opposed_pairs']=sum(raw[a]['skus']==raw[b]['skus'] for a,b in pairs)
        result['/'.join((variant,window,kind))]=stats
        if kind=='text':
            for c in clusters:
                examples.append(dict(variant=variant,window=window,**c))
        if variant=='masked' and window=='before_call' and kind=='text':
            for sig,ids in groups.items():
                orders={labels[i]['order']for i in ids}
                if len(orders)>1:many.append(dict(signature=sig,ids=sorted(ids),orders=len(orders),scopes=dict(Counter(labels[i]['scope']for i in ids)),sims=len({labels[i]['sim']for i in ids})))
    within=[]
    for name in ('last','pair','through_customer','before_call'):
        groups=projections['masked',name,'text']
        for sig,ids in groups.items():
            bysim=defaultdict(list)
            for i in ids:bysim[labels[i]['sim']].append(i)
            for sim,ii in bysim.items():
                if len({labels[i]['order']for i in ii})>1:
                    within.append(dict(window=name,sim=sim,ids=sorted(ii),scopes=sorted({labels[i]['scope']for i in ii})))
    doc=dict(all_attempts=len(labels),agreed=sum(r['scope']!='disagree'for r in labels.values()),prior_order_read=sum(r['prior']for r in raw.values()),metrics=result)
    (HERE/'scores.json').write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
    write(HERE/'collisions.jsonl',examples);write(HERE/'multi-order.jsonl',many);write(HERE/'within-dialogue.jsonl',within)
    for window in ('last','pair','through_customer','before_call'):
        print(window,[(kind,doc['metrics']['masked/'+window+'/'+kind]['opposed_pairs'],doc['metrics']['masked/'+window+'/'+kind]['error_floor'])for kind in ('text','display_target','order_identity','product_basket','sku_basket','identity_and_basket','numbered_target')])
    print('prior',doc['prior_order_read'],'multi',len(many))
if __name__=='__main__':main()
