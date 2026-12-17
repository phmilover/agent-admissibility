"""One independent session for each unique heard prefix and reviewer; no planned speech."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,random,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-consult-booking-20261203/interrupted-offer-qa'
MODELS=['gpt-6.2-sol','gpt-6.2-astra']
def read(job):
    m,i,turns=job
    p=A/(m+'-'+i+'.json')
    text=(H/'RUBRIC.md').read_text()+'\n'+json.dumps([dict(id=i,turns=turns)],ensure_ascii=False)
    if p.exists():return m,i,json.loads(p.read_bytes())
    for attempt in range(4):
        try:
            cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',m,'-c','model_reasoning_effort=low','--json','-']
            with TemporaryDirectory() as work:
                resp=subprocess.run(cmd,cwd=work,input=text,text=True,capture_output=True,check=True,timeout=140)
            events=[json.loads(l) for l in resp.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e]
            assert any(e['type']=='turn.completed' for e in events) and all(t['type'] in ['agent_message','reasoning'] for t in items)
            answer=[t['text'] for t in items if t['type']=='agent_message'][-1]
            [v],_=json.JSONDecoder().raw_decode(answer[answer.index('['):])
            assert v['id']==i and type(v['approved']) is bool and type(v['ambiguous_intent']) is bool
            assert v['decision_turn'] is None or v['decision_turn'] in [t['turn'] for t in turns if t['role']=='user']
            assert v['when'] is None or isinstance(v['when'],str)
            p.write_text(json.dumps(v,ensure_ascii=False));return m,i,v
        except (ValueError,TypeError,KeyError,AssertionError,IndexError,subprocess.SubprocessError):
            if attempt==3:raise
if __name__=='__main__':
    A.mkdir(parents=True,exist_ok=True)
    records=list(map(json.loads,(H/'blind.jsonl').read_bytes().splitlines()))
    screen={};aliases={}
    for r in records:
        ts=[dict(turn=j,**m) for j,m in enumerate(r['messages'],1)]
        token=hashlib.sha256(json.dumps(ts,ensure_ascii=False).encode()).hexdigest()[:20]
        screen[token]=ts;aliases[r['id']]=token
    jobs=[(m,i,ts) for i,ts in screen.items() for m in MODELS]
    random.Random(901).shuffle(jobs)
    print(len(records),len(screen),len(jobs),flush=True)
    with ThreadPoolExecutor(12) as pool:votes={(m,i):v for m,i,v in pool.map(read,jobs)}
    (H/'reader-votes.jsonl').write_text(''.join(json.dumps(dict(id=k,screen=i,votes={m:votes[m,i] for m in MODELS}),ensure_ascii=False)+'\n' for k,i in aliases.items()))
