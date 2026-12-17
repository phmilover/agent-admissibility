"""Fresh isolated screens, separate generated gold and hidden dialogue from judging."""
import importlib.util
import random
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
H=Path(__file__).parent.resolve()
spec=importlib.util.spec_from_file_location('quote_reader',H.parent/'audit.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
MODELS=['gpt-6.1-sol','gpt-6.2-astra']
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def screens():
 display={};links=[]
 for r in rows(H/'dialogs.jsonl'):
    s=r['sentences'];k=r['anchor_index'];neighbor=' '.join(s[k:k+2]) if k+1<len(s) else ' '.join(s[k-1:k+1])
    for unit,text in [('sentence',s[k]),('neighbor',neighbor),('full',r['reply'])]:
        d=dict(question=r['question'],target=r['target'],quote=text);i=sha256(reader.enc(d)).hexdigest()[:20]
        display[i]=d;links.append(dict(id=r['id'],unit=unit,screen=i,length=len(text),text=text))
 return display,links
if __name__=='__main__':
    reader.H=H;reader.ARC=reader.ARC/'long-reply-readers'
    (reader.ARC/'quote-audit').mkdir(parents=True,exist_ok=True)
    views,links=screens()
    jobs=[(m,i,d) for m in MODELS for i,d in views.items()]
    random.Random(7731).shuffle(jobs)
    print('fresh singleton readings',len(jobs),flush=True)
    with ThreadPoolExecutor(12) as pool:votes={(m,i):v for m,i,v in pool.map(reader.read,jobs)}
    for r in links:r['votes']={m:votes[m,r['screen']] for m in MODELS}
    (H/'judgments.jsonl').write_bytes(b''.join(reader.enc(r)+b'\n' for r in links))
