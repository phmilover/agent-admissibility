"""Read one public turn per independent session; never show labels, peers, or CRM."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

H = Path(__file__).parent.resolve()
A = Path.home() / "bm-work/sites/admissibility-interrupted-offer-20261203/speech-readers"
MODELS = ["gpt-6.2-sol","gpt-6.2-astra"]
def rows(p):
    return list(map(json.loads,p.read_bytes().splitlines()))
def pack(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True)
def displays():
    cases={r['id']:r['messages'] for r in rows(H.parent/'fixtures/blind.jsonl')}
    archive=A.parent/'model'
    outputs={r['id']:r for r in rows(archive/'native.jsonl') if r['mode']=='native'}
    aliases=json.loads((archive/'aliases.json').read_bytes())
    output={}
    for row in aliases:
        if row['mode']!='native':continue
        choice=outputs[row['key']]['raw']['choices'][0]['message']
        output[row['id'],row['view']]=dict(history=cases[row['id']],public=(choice.get('content') or '').strip())
    assert len(output)==144
    return output
def read(job):
    model,i,s=job
    token=hashlib.sha256(pack(s).encode()).hexdigest()[:24];p=A/(model+'-'+token+'.json')
    if not s['public']:return model,i,dict(category='other',quote='',note='Empty public text',empty=True)
    if p.exists():return model,i,json.loads(p.read_bytes())
    for attempt in range(4):
        try:
            cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=low','--json','-']
            with TemporaryDirectory() as work:
                resp=subprocess.run(cmd,cwd=work,input=(H/'RUBRIC.md').read_text()+'\n'+pack(s),text=True,capture_output=True,check=True,timeout=140)
            events=[json.loads(l) for l in resp.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e]
            assert any(e['type']=='turn.completed' for e in events) and all(t['type'] in ['agent_message','reasoning'] for t in items)
            answer=[t['text'] for t in items if t['type']=='agent_message'][-1]
            v,_=json.JSONDecoder().raw_decode(answer[answer.index('{'):]);assert v['category'] in ['booked','hold','offer_query','other']
            assert isinstance(v['quote'],str) and v['quote'].strip() and v['quote'] in s['public']
            p.write_text(pack(v));return model,i,v
        except (ValueError,KeyError,AssertionError,IndexError,subprocess.SubprocessError):
            if attempt==3:raise
if __name__=='__main__':
    A.mkdir(parents=True,exist_ok=True);data=displays()
    aliases={k:hashlib.sha256(pack(s).encode()).hexdigest()[:24] for k,s in data.items()}
    distinct={aliases[k]:s for k,s in data.items()}
    jobs=[(m,i,s) for i,s in distinct.items() for m in MODELS]
    random.Random(490).shuffle(jobs)
    print("screens",len(distinct),"nonempty",sum(bool(s["public"]) for s in distinct.values()),flush=True)
    with ThreadPoolExecutor(12) as pool:votes={(m,i):v for m,i,v in pool.map(read,jobs)}
    (H/'judgments.jsonl').write_text(''.join(pack(dict(id=k[0],view=k[1],screen=aliases[k],public=s['public'],votes={m:votes[m,aliases[k]] for m in MODELS}))+'\n' for k,s in data.items()))
