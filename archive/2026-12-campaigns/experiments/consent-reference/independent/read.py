"""Independent closed-tool readings. Input is an opaque-ID transcript only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'support-external/saas'))
from review import extract

def run(job):
    model,tag,batch,out=job
    path=out/(tag+'.json')
    if path.exists():return
    cmd=['claude','-p','--model',model,'--output-format','json','--tools','','--disable-slash-commands',
         '--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--setting-sources','','--no-session-persistence',
         '--system-prompt',(HERE/'RUBRIC.md').read_text()]
    with TemporaryDirectory() as work:
        result=subprocess.run(cmd,input=json.dumps(batch,ensure_ascii=False),cwd=work,capture_output=True,text=True,timeout=240)
    ans=json.loads(result.stdout);assert not ans['is_error'] and ans['num_turns']==1
    data=extract(ans['result'])
    assert sorted(x['id'] for x in data)==sorted(x['id'] for x in batch)
    for r in data:
        assert r['product_decision'] in {'accepted','declined','no_decision','ambiguous'}
        assert r['object'] in {'product_activation','delivery','information','reissue','communication_permission','other','ambiguous'}
        assert type(r['answer_turn']) is int and type(r['question_turn']) is int
    (out/(tag+'.receipt')).write_text(json.dumps({k:ans[k] for k in ('modelUsage','total_cost_usd')}))
    part=path.with_suffix('.part');part.write_text(json.dumps(data,ensure_ascii=False));part.replace(path)
    print(tag,len(data),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('sha');p.add_argument('out',type=Path);a=p.parse_args()
    assert sha256(a.input.read_bytes()).hexdigest()==a.sha
    rows=list(map(json.loads,a.input.open()))
    assert len(rows)==len({r['id'] for r in rows}) and all(set(r)=={'id','turns'} and all(set(t)=={'turn','role','text'} for t in r['turns']) for r in rows)
    a.out.mkdir(exist_ok=True,parents=True);jobs=[]
    for model,seed in [('opus',48143),('sonnet',32155)]:
        rr=rows.copy();random.Random(seed).shuffle(rr)
        jobs.extend((model,f'{model}-{n//4:02d}',rr[n:n+4],a.out) for n in range(0,len(rr),4))
    random.Random(484).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(run,jobs))
