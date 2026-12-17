"""Score independently frozen scope votes and attach actual receipt fields afterwards."""
from collections import Counter,defaultdict
import hashlib,json
from prepare import ARC,HERE,read,write,h

def main():
    key=read(ARC/'key.jsonl');votes=defaultdict(list)
    for r in read(ARC/'votes.jsonl'):votes[r['id']].append(r)
    displays={r['id']:r for r in read(ARC/'blind.jsonl')}
    labels=[];counts=defaultdict(Counter);basis=[]
    for r in key:
        a,b=sorted(votes[r['id']],key=lambda v:v['model']);assert a['model']!=b['model']
        scope=a['scope'] if a['scope']==b['scope'] else 'disagree'
        target='one' if r['items']==1 else 'multi' if r['items'] and r['items']>1 else 'unknown'
        group='success' if r['success'] else 'failure'
        for name in (group,group+'/'+target,group+'/'+r['archive'],group+'/'+r['archive']+'/'+target):
            counts[name][scope]+=1
        ctx=displays[r['id']]
        if r['items']==1 or scope!='whole' or r['task']=='99':
            basis.append(dict(id=r['id'],scope=scope,archive=r['archive'],task=r['task'],size=r['items'],readers=[dict(model=v['model'],scope=v['scope'],turn=v['turn'],question_turn=v['question_turn'],checked=v['verified_quote'],quote_sha256=hashlib.sha256(v['quote'].encode()).hexdigest()) for v in (a,b)]))
        labels.append(dict(**r,scope=scope,size=target,turn_pair=[a['turn'],b['turn']],quote_verified=[a['verified_quote'],b['verified_quote']],votes=[a['scope'],b['scope']],prefix=h(json.dumps(ctx['turns'],sort_keys=True))))
    def counts_overlap(field):
        x,y=({r[field]for r in labels if r['archive']==ar}for ar in ('GPT5','Claude'))
        return dict(gpt5=len(x),claude=len(y),shared=len(x&y),combined=len(x|y))
    uniques=defaultdict(list)
    for r in labels:
        if r['success']:uniques[(r['task'],r['order'])].append(r['scope'])
    patterns=Counter(tuple(sorted(set(x))) for x in uniques.values())
    result=dict(counts=counts,overlap={f:counts_overlap(f) for f in ('task','order','prefix')},successful_task_order_clusters=len(uniques),successful_cluster_patterns={','.join(k):v for k,v in patterns.items()},quote_verification=dict(verified=sum(x for r in labels for x in r['quote_verified']),total=2*len(labels)))
    write(HERE/'labels.jsonl',labels);write(HERE/'evidence-index.jsonl',basis)
    (HERE/'scores.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(result)
if __name__=='__main__':main()
