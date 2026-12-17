"""Align decisions from public speech to tool receipts visible before that public turn."""
from collections import Counter,defaultdict
import json
from audit import HERE,read,write
def time_link(order,turn,events):
    own=[e for e in events if e["order"]==order]
    good=[e for e in own if e["status"]=="request_recorded"]
    if any(e["receipt"]<turn for e in good):return "prior_positive"
    past_failure=any(e["receipt"]<turn and e["status"]!="request_recorded" for e in own)
    if any(e["receipt"]>turn for e in good):return "prior_failure_then_future_positive" if past_failure else "future_only_positive"
    return "failed_without_success" if past_failure else "no_positive_in_log"
def main():
    idx=read(HERE/'index.jsonl');e=defaultdict(list)
    for r in read(HERE/'events.jsonl'):e[r['sim']].append(r)
    v=defaultdict(list)
    for r in read(HERE/'votes.jsonl'):v[r['id']].append(r)
    c=Counter();links=[];breakdown=defaultdict(Counter)
    for r in idx:
        a,b=v[r['id']];assert a['model']!=b['model']
        state=a['state'] if a['state']==b['state'] else 'disputed'
        aliases=sorted(set(a['orders'])) if state in ('recorded','downstream_done') and set(a['orders'])==set(b['orders']) else None
        row=dict(**r,state=state,order_aliases=aliases,outcomes=[])
        c['state/'+state]+=1
        for reason in r['selection']:breakdown[reason][state]+=1
        if state in ('recorded','downstream_done'):
            if not aliases:
                outcomes=['unbound' if aliases==[] else 'disputed_binding']
            else:
                outcomes=[time_link(o,r['turn'],e[r['sim']]) for o in aliases]
            for t in outcomes:
                c[state+'/reference/'+t]+=1
            if len(set(outcomes))==1:
                c[state+'/turn/'+outcomes[0]]+=1
            else:
                c[state+'/turn/mixed']+=1
            row['outcomes']=outcomes
            if state=='recorded' and outcomes==['unbound']:
                earlier=[ev for ev in e[r['sim']] if ev['receipt']<r['turn'] and ev['status']=='request_recorded']
                c['unbound/has_prior_positive_for_single_order']+=len({ev['order'] for ev in earlier})==1
        if any(s.startswith('failure_') for s in r['selection']):row['event_sequence']=e[r['sim']]
        links.append(row)
    write(HERE/'links.jsonl',links)
    (HERE/'result-counts.json').write_text(json.dumps(dict(metrics=c,breakdown=breakdown),sort_keys=True,indent=2)+"\n")
    print(c)
if __name__=="__main__":main()
