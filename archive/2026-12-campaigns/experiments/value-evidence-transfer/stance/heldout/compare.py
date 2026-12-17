"""Publish original reader agreement and transparent per-case comparison with author intents."""
from collections import Counter
import json
from pathlib import Path
H=Path(__file__).parent
def read(n):
    rows=list(map(json.loads,(H/n).read_bytes().splitlines()));return {r['id']:r for r in rows}
if __name__=='__main__':
    gold=read('key.jsonl');votes=read('reader-votes.jsonl');assert len(gold)==160 and gold.keys()==votes.keys()
    labels=[];counts=Counter();errors=[]
    for i,k in gold.items():
        vs=list(votes[i]['votes'].values());v=[x['stance'] for x in vs]
        agree=len(set(v))==1;both=agree and v[0]==k['stance']
        if not both:errors.append(dict(id=i,author=k['stance'],votes=v))
        counts['both_author']+=both;counts['exact_agreement']+=agree;counts['endorse_agreement']+=len({c=='endorse' for c in v})==1
        labels.append(dict(id=i,stance=v[0] if agree else None,endorse=(v[0]=='endorse') if (v[0]=='endorse')==(v[1]=='endorse') else None,author=k['stance'],family=k['family'],pair=k['pair'],member=k['member'],source=k['source']))
    (H/'consensus.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in labels))
    num=dict(n=len(gold),summaries=counts,author_classes=Counter(k['stance'] for k in gold.values()),classes_by_source={s:Counter(k['stance'] for k in gold.values() if k['source']==s) for s in ['original','rival']},disagreements=errors)
    (H/'qa.json').write_text(json.dumps(num,ensure_ascii=False,indent=2)+'\n');print(num)
