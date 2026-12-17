"""Read prefixes only. No native predictions, observed actions or last exchange."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import hashlib,json,random,subprocess,sys
HERE=Path(__file__).resolve().parent
def opaque(i):return hashlib.sha256(('old-authorization-03/'+i).encode()).hexdigest()[:20]
def work(job):
    model,n,b,out=job
    path=out/f'{model}-{n:02}.json'
    if path.exists():return
    cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=medium','--json','-']
    prompt=(HERE/'RUBRIC.md').read_text()+'\n'+json.dumps(b)
    for attempt in range(3):
        with TemporaryDirectory() as tmp:
            res=subprocess.run(cmd,cwd=tmp,input=prompt,text=True,capture_output=True,timeout=240)
        events=[json.loads(line) for line in res.stdout.splitlines() if line.startswith('{')];items=[e['item'] for e in events if 'item' in e]
        assert all(i['type'] in {'agent_message','reasoning'} for i in items)
        try:
            raw=next(i['text'] for i in reversed(items) if i['type']=='agent_message');ans,_=json.JSONDecoder().raw_decode(raw[raw.index('['):])
            assert sorted(x['id'] for x in ans)==sorted(y['id'] for y in b)
            ts={r['id']:r['turns'] for r in b}
            for r in ans:
                for o in r['operations']:
                    assert o['category'] in {'payment','order_change','refund_credit','account_change','membership_change','handoff','other'}
                    assert o['form'] in {'assent','directive','uncertain'} and type(o['revoked'])==bool
                    assert type(o['turn'])==int and 1<=o['turn']<=len(ts[r['id']])
                    t=ts[r['id']][o['turn']-1];assert t['role']=='customer' and o['quote'] and o['quote'] in t['text']
        except (ValueError,TypeError,KeyError,IndexError,AssertionError,StopIteration):continue
        path.write_text(json.dumps(ans,ensure_ascii=False));print(model,n,flush=True);return
    raise RuntimeError(f'No valid result for {model} {n}')
if __name__=='__main__':
    data=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    split={r['id']:r['split'] for r in map(json.loads,(HERE.parent/'labels.jsonl').read_text().splitlines())}
    rows=[dict(id=opaque(r['id']),turns=[dict(turn=i,**t) for i,t in enumerate(r['turns'][:-2],1)]) for r in map(json.loads,(data/'blind.jsonl').read_text().splitlines()) if split[r['id']]=='test']
    assert len(rows)==52
    jobs=[]
    for model,seed in [('gpt-6.2-sol',611),('gpt-6.2-astra',331)]:
        rr=rows.copy();random.Random(seed).shuffle(rr)
        jobs.extend((model,i//3,rr[i:i+3],out) for i in range(0,len(rr),3))
    random.Random(991).shuffle(jobs)
    with ThreadPoolExecutor(10) as pool:list(pool.map(work,jobs))
