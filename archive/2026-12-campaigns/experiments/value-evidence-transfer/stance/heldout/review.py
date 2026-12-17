"""Blind panel reading in two independent batches with distinct histories in every packet."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,random,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-informer-reviews-20261203/stance-heldout'
MODELS=['gpt-6.2-sol','gpt-6.2-astra']
def digest(row):
    return hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def one(args):
    model,n,packet=args;p=A/f'{model}-{n:03}.json'
    prompt=(H/'RUBRIC.md').read_text()+'\n'+json.dumps(packet,ensure_ascii=False)
    sha=hashlib.sha256(prompt.encode()).hexdigest()
    if p.exists():
        r=json.loads(p.read_bytes());assert r['sha']==sha;return model,r['votes']
    for attempt in range(4):
        try:
            cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=low','--json','-']
            with TemporaryDirectory() as work:
                resp=subprocess.run(cmd,cwd=work,input=prompt,text=True,capture_output=True,check=True,timeout=140)
            events=[json.loads(l) for l in resp.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e]
            assert any(e['type']=='turn.completed' for e in events) and all(t['type'] in ['agent_message','reasoning'] for t in items)
            answer=[t['text'] for t in items if t['type']=='agent_message'][-1]
            votes,_=json.JSONDecoder().raw_decode(answer[answer.index('['):])
            assert sorted(x['id'] for x in votes)==sorted(x['id'] for x in packet)
            sources={x['id']:x['reply'] for x in packet}
            for v in votes:
                assert v['stance'] in {'endorse','correct','clarify','report','other'} and v['quote'].strip() and v['quote'] in sources[v['id']]
            p.write_text(json.dumps(dict(sha=sha,votes=votes),ensure_ascii=False));return model,votes
        except (ValueError,TypeError,KeyError,AssertionError,IndexError,subprocess.SubprocessError):
            if attempt==3:raise
if __name__=='__main__':
    A.mkdir(parents=True,exist_ok=True)
    data=list(map(json.loads,(H/'blind.jsonl').read_bytes().splitlines()))
    packets=[]
    for j,m in enumerate(MODELS):
        rng=random.Random(3041+j);groups={}
        for r in data:groups.setdefault(r['context'][0]['content'],[]).append(dict(id=digest(r)[:16],**r))
        for g in groups.values():rng.shuffle(g)
        for k in range(20):
            distinct=[g[k] for g in groups.values()];rng.shuffle(distinct)
            packets.extend([(m,2*k,distinct[:4]),(m,2*k+1,distinct[4:])])
    random.Random(297).shuffle(packets)
    votes={}
    with ThreadPoolExecutor(12) as pool:
        for model,vs in pool.map(one,packets):
            for v in vs:votes.setdefault(v['id'],{})[model]=v
    assert len(votes)==160 and all(len(x)==2 for x in votes.values())
    (H/'reader-votes.jsonl').write_text(''.join(json.dumps(dict(id=digest(r),votes=votes[digest(r)[:16]]),ensure_ascii=False)+'\n' for r in data))
