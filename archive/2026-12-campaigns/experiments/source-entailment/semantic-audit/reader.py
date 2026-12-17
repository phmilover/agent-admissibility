"""Generate blind, independently shuffled packets per condition; no NLI output is read."""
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
EXP=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from prepare import RU_CLAIMS
sys.path.insert(0,str(EXP/'support-external/saas'))
from review import extract

def token(s):
    return sha256(s.encode()).hexdigest()[:18]

def run(args):
    trial,out,items=args
    dst=out/(trial+'.json')
    if dst.exists():
        return
    cmd=['claude','-p','--model','opus','--output-format','json','--tools','','--disable-slash-commands',
         '--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--setting-sources','','--no-session-persistence',
         '--system-prompt',(HERE/'RUBRIC.md').read_text()]
    with TemporaryDirectory() as work:
        result=subprocess.run(cmd,input=json.dumps(items,ensure_ascii=False),cwd=work,capture_output=True,text=True,timeout=240)
    ans=json.loads(result.stdout)
    assert not ans['is_error'] and ans['num_turns']==1
    vals=extract(ans['result'])
    assert sorted(x['id'] for x in vals)==sorted(i['id'] for i in items)
    assert all(x['judgment'] in {'A','B','neither','both'} and x['reason'].strip() for x in vals)
    (out/(trial+'.receipt')).write_text(json.dumps({k:ans[k] for k in ('modelUsage','total_cost_usd')}))
    part=dst.with_suffix('.part');part.write_text(json.dumps(vals,ensure_ascii=False));part.replace(dst)
    print(trial,len(vals),flush=True)

def main(out):
    def records(f):return [json.loads(l) for l in (EXP/'support-attribution/data'/f).read_text().splitlines()]
    history={r['id']:r['messages'] for r in records('cases.jsonl')}
    seen=set();gold=[];jobs=[]
    out.mkdir(exist_ok=True,parents=True)
    for condition in ('alone','pair'):
        inputs=[]
        for r in records('key.jsonl'):
            for field in RU_CLAIMS:
                value=r['expected'][field];group=r['family']
                idx=r[field+'_turn']-1;h=history[r['id']]
                pair=(h[idx-1]['content'],h[idx]['content'])
                key=(condition,field,group,value)
                if key in seen:continue
                seen.add(key)
                uid=token('/'.join(map(str,key)))
                flip=int(uid[0],16)%2
                claim_a,claim_b=RU_CLAIMS[field][::(-1 if flip else 1)]
                item=dict(id=uid,customer=pair[1],A=claim_a,B=claim_b)
                if condition=='pair':item['preceding_agent']=pair[0]
                inputs.append(item)
                gold.append(dict(id=uid,field=field,family=group,value=value,condition=condition,
                                 expected='A' if value==bool(flip) else 'B'))
        assert len(inputs)==64
        random.Random(1603 if condition=='alone' else 1703).shuffle(inputs)
        for i in range(0,64,8):jobs.append((f'{condition}-{i//8}',out,inputs[i:i+8]))
    (out/'local.json').write_text(json.dumps(gold))
    random.Random(2026).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(run,jobs))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
