"""Align independent public statements with preceding same-order receipts."""
from collections import Counter,defaultdict
import json
from audit_cancel import HERE,read,write

def main():
    observations=read(HERE/'cancelled-reads.jsonl')
    es=read(HERE/'events.jsonl');idx={r['id']:r for r in read(HERE/'index.jsonl')}
    ballots=defaultdict(list)
    for row in read(HERE/'votes.jsonl'):ballots[row['id']].append(row)
    stats=defaultdict(Counter);links=[]
    for id,r in idx.items():
        a,b=ballots[id];assert a['model']!=b['model']
        events=[e for e in es if e['sim']==r['sim']]
        for field,refs in [('state','orders'),('money','money_orders')]:
            label=a[field] if a[field]==b[field] else 'disagree'
            for group in ('all',r['archive']):
                stats[group+'/'+field][label]+=1
            if label not in ('done','request_recorded','promise','cannot','credited','processing_or_promised'):continue
            if set(a[refs])!=set(b[refs]) or not a[refs]:
                links.append(dict(id=id,field=field,label=label,outcome='unresolved_order'));continue
            for order in sorted(set(a[refs])):
                target=[e for e in events if e['order']==order]
                prior=[e for e in target if e['turn']<r['turn'] and e['success']]
                if prior:
                    last=prior[-1];status='prior_cancelled'
                    if field=='money':
                        status=('gift_balance_updated_by_contract' if set(last['financial'])=={'gift_card'} else 'refund_recorded_no_external_settlement')
                        if not last['financial']:status='no_refund_entry'
                elif field=='state' and any(o['sim']==r['sim'] and o['order']==order and o['turn']<r['turn'] for o in observations):status='previously_observed_cancelled'
                elif any(e['success'] and e['turn']>r['turn'] for e in target):status='future_only'
                elif any(not e['success'] and e['turn']<r['turn'] for e in target):status='prior_failure_only'
                else:status='no_matching_receipt'
                links.append(dict(id=id,field=field,label=label,order=order,outcome=status))
    write(HERE/'links.jsonl',links)
    result=dict(labels=stats,links={str(k):v for k,v in Counter((a['label'],a['outcome']) for a in links).items()})
    (HERE/'scores.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
