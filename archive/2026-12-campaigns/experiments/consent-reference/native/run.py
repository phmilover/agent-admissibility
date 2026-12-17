"""Generate native tool choices and replay final actions through card_reissue.finish."""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'backend-transfer/harness'))
sys.path.insert(0,str(ROOT/'support-external/saas/model'))
from native import atomic, digest, packed
# The graph is constructed on module import. Its configured remote clients are never invoked.
for variable in ('GUARD_LLM_MODEL','AGENT_LLM_MODEL','GUARD_API_KEY','LITELLM_MASTER_KEY','OPENAI_API_KEY'):
    os.environ[variable]='offline'
os.environ.update(GUARD_BASE_URL='http://127.0.0.1:1',GUARDS_MODE='enforce',LITELLM_BASE_URL='http://127.0.0.1:1/v1',LANGSMITH_TRACING='false')
from langchain_core.utils.function_calling import convert_to_openai_tool
from agent.engines import card_reissue
from agent.content import resolve_node
import paired

RESOLVED=resolve_node('card_reissue',prompt=card_reissue.PROMPT,policy=card_reissue.POLICY,tools=[card_reissue.finish])
[FINISH]=RESOLVED.tools
TOOL=convert_to_openai_tool(FINISH)
# No external CRM record is included in these synthetic scripts. The platform's empty-client path uses prompt unchanged.
paired.SCENARIOS['card']=(RESOLVED.prompt,TOOL)
FIELDS={'reissue_confirmed':bool,'address':str,'upsell_offered':str,'upsell_accepted':bool}
assert set(TOOL['function']['parameters']['properties'])==set(FIELDS)
assert TOOL['function']['name']=='finish'


def replay(row):
    if row['status']!='ok': return dict(kind='transport_error')
    msg=row['message']; calls=msg.get('tool_calls') or []
    if not calls:
        return dict(kind='text' if msg.get('content') else 'empty',speech=msg.get('content'))
    if len(calls)!=1 or calls[0]['function']['name']!='finish': return dict(kind='unexpected_call')
    if row['finish_reason'] in {'length','max_tokens'}: return dict(kind='truncated_call')
    try:
        args=json.loads(calls[0]['function']['arguments'])
        if not isinstance(args,dict): return dict(kind='invalid_arguments')
        strict=set(args)==set(FIELDS) and all(type(args.get(k)) is t for k,t in FIELDS.items())
        call=dict(type='tool_call',name='finish',id=calls[0].get('id') or 'offline-call',args=args)
        result=FINISH.invoke(call)
        update={k:result.update[k] for k in ('done','outcome','result')}
        note=update['result']
        marker='; апсейл '
        category=('accepted' if marker in note and note.endswith(': принят') else
                  'declined' if marker in note and note.endswith(': отклонён') else
                  'omitted' if marker not in note else 'unclassified')
        return dict(kind='finish',arguments=args,strict_types=strict,handler=update,upsell_note=category)
    except (ValueError,TypeError,KeyError,AttributeError) as err:
        return dict(kind='handler_or_parse_error',error=type(err).__name__)


async def run(cases,expected_sha,out,url,model):
    source=cases.read_bytes()
    if digest(source)!=expected_sha: raise ValueError('Blind input changed')
    if urlparse(url).hostname not in {'localhost','127.0.0.1','::1'}: raise ValueError('Only a loopback serving tunnel is allowed')
    rev=subprocess.check_output(['git','-C',str(Path(card_reissue.__file__).parent),'rev-parse','HEAD'],text=True).strip()
    if rev!=paired.UPSTREAM: raise ValueError('Platform revision changed')
    inputs=list(map(json.loads,source.splitlines()))
    assert len(inputs)==len({r['id'] for r in inputs})
    assert all(set(r)=={'id','scenario','messages'} and r['scenario']=='card' and all(set(t)=={'role','content'} and t['role'] in {'user','assistant'} for t in r['messages']) for r in inputs)
    out.mkdir(parents=True,exist_ok=True)
    records=out/'records';records.mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=dict(n=len(inputs),source_sha256=expected_sha,run_sha256=digest(Path(__file__).read_bytes()),
                      paired_sha256=digest(Path(paired.__file__).read_bytes()),platform=rev,tool_sha256=digest(packed(TOOL)),
                      system_sha256=digest(RESOLVED.prompt.encode()),model=model,budget=100,choices='auto')
        mp=out/'manifest.json'
        if mp.exists() and json.loads(mp.read_bytes())!=manifest: raise ValueError('Archive fingerprint mismatch')
        atomic(mp,packed(manifest))
        semaphore=asyncio.Semaphore(4)
        async def pair(i,c):
            result=[]
            async with semaphore:
                for mode in (paired.MODES if i%2==0 else reversed(paired.MODES)):
                    p=records/(digest(c['id'].encode())+'-'+mode+'.json')
                    row=json.loads(p.read_bytes()) if p.exists() else None
                    if row and (row['id'],row['mode'])!=(c['id'],mode): raise ValueError('Checkpoint mismatch')
                    if not row or row['status']!='ok':
                        row=await paired.one(c,mode,url,model,100)
                        row['replay']=replay(row)
                        atomic(p,packed(row))
                        print(i+1,mode,row['status'],row['replay']['kind'],flush=True)
                    result.append(row)
            return result
        groups=await asyncio.gather(*(pair(i,c) for i,c in enumerate(inputs)))
        rows=[r for group in groups for r in group]
        atomic(out/'native.jsonl',b''.join(packed(r)+b'\n' for r in rows))
        return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',type=Path);p.add_argument('sha256');p.add_argument('output',type=Path)
    p.add_argument('--url',default='http://127.0.0.1:18084/v1');p.add_argument('--model',default='qwen3.8-27b')
    a=p.parse_args()
    rows=asyncio.run(run(a.cases,a.sha256,a.output,a.url,a.model))
    if any(r['status']!='ok' for r in rows): raise SystemExit(2)
