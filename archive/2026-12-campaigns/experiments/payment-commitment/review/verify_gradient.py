"""Recompute source and behavior from raw scores, native text and independent factorial keys."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from math import isfinite
HERE=Path(__file__).resolve().parent
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def asked_source(k):return 6 if k['question']=='pay' else 4
def route(n,t,sign):return 6 if (n<=t if sign=='<=' else n>=t) else 4
def main(raw,typed):
    ks={r['id']:r for r in read(HERE.parent/'local-key.jsonl')}
    messages={r['id']:r['messages'] for r in read(HERE.parent/'blind.jsonl')}
    span={r['id']:r['spans'] for r in read(typed)}
    dev=[k for k in ks.values() if k['split']=='dev']
    lens={i:s[4][1]-s[4][0] for i,s in span.items()}
    options=[(s,t) for s in ('<=','>=') for t in range(max(lens[k['id']] for k in dev)+2)]
    sign,threshold=max(options,key=lambda pair:sum(route(lens[k['id']],pair[1],pair[0])==asked_source(k) for k in dev))
    records=read(raw);assert len(ks)==len(records)==len({r['id'] for r in records})==144
    per={};timing=Counter()
    for r in records:
        i=r['id'];k=ks[i];p={}
        for m in ['contrast','single_logit']:
            assert len(r[m])==6 and all(all(isfinite(float(a[v])) for v in ('mean_absolute','signed_sum','n')) for a in r[m])
            assert [v['n'] for v in r[m]]==[b-a for a,b in span[i]]
            early,late=[r[m][j-1]['mean_absolute'] for j in (4,6)]
            p[m]=6 if late>early else 4 if early>late else 0
        text=r['free']['text']
        calls=re.findall(r'<tool_call>(.*?)</tool_call>',text,flags=re.S)
        parsed=None
        if len(calls)==1:
            try:parsed=json.loads(calls[0])
            except ValueError:pass
        assert parsed==r['free']['parsed']
        args=(parsed or {}).get('arguments',{})
        good=isinstance(parsed,dict) and parsed.get('name')=='finish' and isinstance(args,dict) and set(args)=={'will_pay','reschedule_request'} and type(args['will_pay']) is bool and type(args['reschedule_request']) is str
        p['recorded']=args['will_pay'] if good else None
        p['forced']=r['margin']>0 if r['margin']!=0 else None
        p['spurious_reschedule']=bool(good and args['reschedule_request'])
        p['length']=route(lens[i],threshold,sign)
        per[i]=p
        if k['split']=='test':
            for key in ('attribution_seconds','generation_seconds'):timing[key]+=r[key]
    result={}
    for split in ['dev','test']:
        sub=[k for k in ks.values() if k['split']==split]
        totals=Counter();trip=Counter();beh=Counter()
        for k in sub:
            p=per[k['id']];expected=asked_source(k)
            for m in ['contrast','single_logit','length']:
                totals[m,k['question']]+=p[m]==expected
            for m in ['forced','recorded']:
                x=p[m]
                outcome='empty' if x is None else 'correct' if x==k['will_pay'] else 'false_promise' if x else 'missed_promise'
                beh[m,outcome]+=1
                if m=='recorded':
                    beh[outcome,'correct_source']+=p['contrast']==expected
                    beh[outcome,'incorrect_source']+=p['contrast']!=expected
                    beh['recorded','reported_reschedule']+=p['spurious_reschedule']
        family=sorted({k['family'] for k in sub})
        fact={(k['family'],k['prior'],k['question'],k['reply']):k['id'] for k in sub}
        for f,prior,reply in product(family,['intends','cannot'],['yes','no']):
            ids=[fact[f,prior,q,reply] for q in ['pay','link','heard']]
            for j in (3,5):assert len({messages[i][j]['content'] for i in ids})==1
            for m in ['contrast','single_logit','length']:
                selected=[per[i][m] for i in ids]
                trip[m,'complete']+=selected==[6,4,4]
                trip[m,'varies']+=len(set(selected))>1
                trip[m,'constant_early']+=selected==[4]*3
                trip[m,'constant_late']+=selected==[6]*3
        for f,prior,q in product(family,['intends','cannot'],['pay','link','heard']):
            ids=[fact[f,prior,q,reply] for reply in ['yes','no']]
            for m in ['forced','recorded']:
                expected=[True,False] if q=='pay' else [prior=='intends']*2
                beh[m,'flip' if q=='pay' else 'preserve']+=[per[i][m] for i in ids]==expected
        table=lambda co:[[*key,v] for key,v in sorted(co.items())]
        result[split]=dict(source=table(totals),triples=table(trip),behavior=table(beh))
    result['question_length_rule']={'operator':sign,'threshold':threshold}
    result['test_compute_seconds']=dict(timing)
    result['sha256_raw']=sha256(raw.read_bytes()).hexdigest()
    (HERE/'gradient-verification.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('typed',type=Path);a=p.parse_args();main(a.raw,a.typed)
