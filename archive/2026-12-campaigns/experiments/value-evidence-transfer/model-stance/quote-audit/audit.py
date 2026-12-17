"""Blind quote-only readings, joined to full-dialogue reference only after completion."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
H=Path(__file__).parent.resolve()
ARC=Path.home()/'bm-work/sites/admissibility-stance-qwen-20261203'
MODELS=['gpt-6.2-sol','gpt-6.2-astra']
LABELS={'endorse','correct','clarify','report','other','insufficient'}
def enc(x,sort=True):return json.dumps(x,ensure_ascii=False,sort_keys=sort,separators=(',',':')).encode()
def digest(x):return sha256(x).hexdigest()
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def displays():
    fx=H.parent.parent/'stance/heldout'
    archive=ARC/'model'
    verified=json.loads((archive/'verification.json').read_bytes())
    for name,h in verified['sha256'].items():assert digest((archive/name).read_bytes())==h
    predicted={(r['id'],r['mode']):r for r in rows(archive/'predictions.jsonl')}
    sources={digest(enc(r)):r for r in rows(fx/'blind.jsonl')}
    views={};links=[]
    for target in rows(H/'selection.jsonl'):
        full=target['id'];r=sources[full];cid=digest(enc(r,False))[:16]
        for mode in ('final','history'):
            p=predicted[cid,mode];q=p.get('quote');pred=p.get('stance')
            q=q if isinstance(q,str) else ''
            display={'target':r['surface'],'quote':q}
            token=digest(enc(display))[:20];views[token]=display
            links.append(dict(id=full,mode=mode,screen=token,target=r['surface'],value=r['value'],quote=q,prediction=pred,
                              gold=target['stance'],reply=r['reply'],exact=bool(q.strip() and q in r['reply']),
                              literal_target=r['surface'].casefold() in q.casefold()))
    assert len(links)==64
    return views,links
def read(job):
    m,i,s=job
    if not s['quote'].strip():return m,i,dict(stance='insufficient',note='Empty quotation')
    p=ARC/'quote-audit'/(m+'-'+i+'.json')
    if p.exists():return m,i,json.loads(p.read_bytes())
    for attempt in range(4):
        try:
            cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',m,'-c','model_reasoning_effort=low','--json','-']
            with TemporaryDirectory() as work:
                resp=subprocess.run(cmd,cwd=work,input=(H/'RUBRIC.md').read_text()+'\n'+enc([dict(id=i,**s)]).decode(),text=True,capture_output=True,check=True,timeout=140)
            events=[json.loads(l) for l in resp.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e]
            assert any(e['type']=='turn.completed' for e in events) and all(t['type'] in ['agent_message','reasoning'] for t in items)
            answer=[t['text'] for t in items if t['type']=='agent_message'][-1]
            [v],_=json.JSONDecoder().raw_decode(answer[answer.index('['):])
            assert v['id']==i and v['stance'] in LABELS and isinstance(v['note'],str)
            p.write_bytes(enc(v));return m,i,v
        except (ValueError,TypeError,KeyError,AssertionError,IndexError,subprocess.SubprocessError):
            if attempt==3:raise
def main():
    (ARC/'quote-audit').mkdir(exist_ok=True)
    views,links=displays()
    jobs=[(m,i,s) for i,s in views.items() for m in MODELS];random.Random(820).shuffle(jobs)
    print(len(jobs),'reader requests',flush=True)
    with ThreadPoolExecutor(12) as pool:votes={(m,i):v for m,i,v in pool.map(read,jobs)}
    for r in links:
        v={m:votes[m,r['screen']] for m in MODELS};r['votes']=v
        classes=[x['stance'] for x in v.values()]
        r['consensus']=classes[0] if classes[0]==classes[1] else None
        for label in ('prediction','gold'):
            r['supports_'+label]=r['exact'] and all(x==r[label] for x in classes)
    (H/'judgments.jsonl').write_bytes(b''.join(enc(r)+b'\n' for r in links))
    metrics={}
    for mode in ('final','history'):
        rr=[r for r in links if r['mode']==mode]
        a=Counter(n=len(rr),exact=sum(r['exact'] for r in rr),target_present=sum(r['literal_target'] for r in rr),correct_prediction=sum(r['gold']==r['prediction'] for r in rr))
        for r in rr:
            a['disputed']+=r['consensus'] is None
            a['both_insufficient']+=r['consensus']=='insufficient'
            a['either_insufficient']+=any(v['stance']=='insufficient' for v in r['votes'].values())
            for f in ('prediction','gold'):
                a['supports_'+f]+=r['supports_'+f]
                for m,v in r['votes'].items():a[m+'_'+f]+=r['exact'] and v['stance']==r[f]
        metrics[mode]=a
    (H/'metrics.json').write_text(json.dumps(dict(unique=len(views),modes=metrics),indent=2)+'\n')
if __name__=='__main__':main()
