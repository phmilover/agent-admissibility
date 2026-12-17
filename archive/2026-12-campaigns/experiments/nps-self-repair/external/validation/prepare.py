"""Publish manually allowlisted source spans; preserve original role and turn number."""
from collections import defaultdict
import csv,hashlib,json,random,re
from pathlib import Path
H=Path(__file__).parent
db={r['conversation_id'][4:12]:r['utterances'] for r in json.loads((Path.home()/'bm-work/sites/admissibility-taskmaster-repairs-20261203/woz-dialogs.json').read_bytes())}
q=list(map(json.loads,(H/'queue.jsonl').read_text().splitlines()))
items=defaultdict(list)
for l in (H/'spans.tsv').read_text().splitlines():
    n,j,s=l.split('\t');n=int(n);j=int(j)
    t=db[q[n-1]['id']][j-1];assert t['index']+1==j
    assert re.search('.*?'.join(re.escape(p.strip()) for p in s.split('[…]')),t['text'],re.I)
    items[n].append(dict(turn=j,role=t['speaker'].lower(),text=s))
blind=[];ix=[]
for r in csv.DictReader((H/'selection.tsv').open(),delimiter='\t'):
    n=int(r['rank'])
    if r['decision'] not in ['retain','revise']:continue
    for phase,num in [('early',r['early']),('late',r['late'])]+([('offered',16 if n==1 else 3)] if r['decision']=='retain' else []):
        cut=int(num);i=hashlib.sha256(('numeric21/'+q[n-1]['id']+'/'+phase).encode()).hexdigest()[:20]
        turns=[t for t in items[n] if t['turn']<=cut];assert turns[-1]['turn']==cut
        blind.append(dict(id=i,slot=r['slot'],turns=turns));ix.append(dict(id=i,rank=n,source=q[n-1]['id'],phase=phase,cut=cut,direction=r['decision']))
random.Random(729).shuffle(blind)
for f,rows in [('blind.jsonl',blind),('index.jsonl',ix)]:
    (H/f).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
