"""Publish original reader disagreements and keep consensus decisions separate from author labels."""
from collections import Counter
import json,re
from pathlib import Path
H=Path(__file__).parent
def read(n):
    return {r['id']:r for r in map(json.loads,(H/n).read_bytes().splitlines())}
def clock(x):
    if x is None:return None
    d=next((k for k in ('понедельник','вторник','сред','четверг','пятниц','суббот','воскрес') if k in x.lower()),None)
    t=re.search(r'(\d{1,2})[:.](\d\d)',x)
    return (d,int(t[1]),int(t[2])) if d and t else ('unnormalized',x)
if __name__=='__main__':
    gold=read('key.jsonl');votes=read('reader-votes.jsonl');plans=read('plans.jsonl');blind=read('blind.jsonl')
    assert set(gold)==set(votes)==set(plans)==set(blind)
    counts=Counter();detail=[];consensus=[]
    for i,k in gold.items():
        p=plans[i];assert p['planned_text'].startswith(p['heard_text']) and len(p['heard_text'])==p['cut_chars'] and p['heard_text']==blind[i]['messages'][p['turn']-1]['content']
        values=list(votes[i]['votes'].values());v0,v1=values
        issues=[]
        entry={'id':i,'split':k['split']}
        for f in ('approved','when','decision_turn','ambiguous_intent'):
            vals=[clock(v[f]) if f=='when' else v[f] for v in values]
            if vals[0]==vals[1]:
                entry[f]=v0[f]
                counts[f+'_agreement']+=1
                if f in k:
                    want=clock(k[f]) if f=='when' else k[f]
                    if vals[0]==want:counts[f+'_both_match_author']+=1
                    else:issues.append(f+'_both_differ_author')
            else:
                entry[f]=None
                issues.append(f+'_readers_differ')
        if issues:detail.append(dict(id=i,issues=issues))
        consensus.append(dict(**entry,issues=issues))
    (H/'consensus.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in consensus))
    out=dict(n=len(gold),unique_heard=len({r['screen'] for r in votes.values()}),agreement=counts,
             disagreements=detail,splits={s:dict(Counter(str(k['approved']) for k in gold.values() if k['split']==s)) for s in ('dev','test')})
    (H/'qa.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(out)
