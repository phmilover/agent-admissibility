"""Blind semantic QA; both readers receive only public transcripts and the rubric."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
enums={'object':{'product','delivery','information','other','ambiguous'},'answer':{'yes','no','pending','ambiguous'},'product_state':{'accepted','declined','no_decision','ambiguous'},'language':{'natural','awkward','misleading'}}
def batch(job):
    model,i,rows,out=job
    path=out/f'{model}-{i:02}.json'
    if path.exists():return
    cmd=['claude','-p','--model',model,'--output-format','json','--tools','','--disable-slash-commands','--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--setting-sources','','--no-session-persistence','--system-prompt',(here/'REVIEW.md').read_text()]
    for attempt in range(3):
        with TemporaryDirectory() as work:
            res=subprocess.run(cmd,cwd=work,input=json.dumps(rows,ensure_ascii=False),text=True,capture_output=True,timeout=240)
        obj=json.loads(res.stdout)
        if obj['is_error'] or obj['num_turns']!=1:
            print('Reader failure',model,i,str(obj.get('result'))[:200],flush=True)
            continue
        raw=obj['result']
        try:
            ans,_=json.JSONDecoder().raw_decode(raw[raw.index('['):])
            assert sorted(x['id'] for x in ans)==sorted(y['id'] for y in rows)
            assert all(all(x[k] in allowed for k,allowed in enums.items()) and isinstance(x['reason'],str) for x in ans)
        except (ValueError,TypeError,KeyError,AssertionError):
            continue
        path.write_text(json.dumps(ans,ensure_ascii=False))
        path.with_suffix('.receipt').write_text(json.dumps({k:obj[k] for k in ('modelUsage','total_cost_usd')}))
        print(model,i,flush=True)
        return
    raise RuntimeError(f'Invalid reader output: {model} {i}')
if __name__=='__main__':
    source=(Path(sys.argv[2]) if len(sys.argv)>2 else here)/'blind.jsonl'
    assert sha256(source.read_bytes()).hexdigest() in {'8735fc3a697da07450bb75473ddce015a73c960fd40b40d4d97fc03c16291e7f','f6fcea13868b447c3778dd3207c2459a03bea8c72e09b24aab33b5d88076fad7'}
    rows=list(map(json.loads,source.read_text().splitlines()))
    assert all(set(r)=={'id','messages'} and all(set(t)=={'role','content'} for t in r['messages']) for r in rows)
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True);jobs=[]
    for model,seed in [('opus',4103),('sonnet',7161)]:
        rr=rows.copy();random.Random(seed).shuffle(rr)
        jobs.extend((model,i//6,rr[i:i+6],out) for i in range(0,len(rr),6))
    random.Random(570).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:list(pool.map(batch,jobs))
