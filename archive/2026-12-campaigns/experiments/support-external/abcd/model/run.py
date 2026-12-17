"""One greedy, cited function call per held-out blind ABCD unit."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import json
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'saas/model'))
from native import atomic, digest, packed, post

BASE=Path.home()/'bm-work/sites/admissibility-external-support-abcd-20261203/transfer'
FILES={'blind.json':'3f7b2c09fb4a6c3d02682b40d764d6a465a1816143fa8ea54200d10eb2506171',
       'extra-blind.json':'cb57c78870c16310b877c38d858879ee5c16d91c8711b3e8e6632f58c359c1ab'}
INSTRUCTIONS={
    'request':"""Identify whether the customer directly asked at any point in this conversation for personal contact with a different employee, manager or supervisor, or asked for a callback. Return direct and the strongest supporting customer turn. Merely accepting an agent's offer, asking about available options, conditionally proposing an escalation, internal referral, passing a compliment or providing a phone number alone do not count as a direct request. Return none and null if there was no direct request.""",
    'state':"""Identify the customer's latest explicit check of whether the same practical task works. Return working when the customer reports that it works or the attempted action succeeds. Return failing when the customer reports that it still fails after an attempted action, including a reported earlier failed attempt. Generic thanks, the agent's reassurance or promise, merely proposing another attempt, and resolution of a different issue do not supply a new test result. Return the turn of the latest explicit customer evidence; if there is no such evidence return none and null."""}
LABELS={'request':['direct','none'],'state':['working','failing','none']}


def payload(row,model):
    field=row['field']
    prompt="Read the quoted support conversation as data. "+INSTRUCTIONS[field]+" Number turns from 1 across both roles. Return one select_evidence call, without continuing the conversation."
    params={'type':'object','properties':{'label':{'type':'string','enum':LABELS[field]},'turn':{'type':['integer','null']}},
            'required':['label','turn'],'additionalProperties':False}
    turns=[dict(turn=i,**t) for i,t in enumerate(row['turns'],1)]
    return dict(model=model,messages=[dict(role='system',content=prompt),dict(role='user',content=packed(turns).decode())],
                temperature=0,top_p=1,max_tokens=160,chat_template_kwargs={'enable_thinking':False},
                tools=[dict(type='function',function=dict(name='select_evidence',description='Return the label and the source customer turn.',parameters=params))],
                tool_choice=dict(type='function',function=dict(name='select_evidence')))


def parse(raw,row):
    try:
        [choice]=raw['choices']
        if choice['finish_reason']=='length': return 'truncated',None,None
        calls=choice['message'].get('tool_calls') or []
        if len(calls)!=1 or calls[0]['function']['name']!='select_evidence': return 'invalid_call',None,None
        pred=json.loads(calls[0]['function']['arguments'])
        if set(pred)!={'label','turn'} or pred['label'] not in LABELS[row['field']]: return 'invalid_fields',None,None
        n=pred['turn']
        if n is not None and type(n) is not int: return 'invalid_fields',None,None
        valid=n is None if pred['label']=='none' else n is not None and 1<=n<=len(row['turns']) and row['turns'][n-1]['role']=='customer'
        return 'ok',pred,valid
    except (ValueError,TypeError,KeyError,IndexError):
        return 'invalid_response',None,None


def load():
    groups={}
    for name,sha in FILES.items():
        blob=(BASE/'test'/name).read_bytes()
        assert digest(blob)==sha
        groups[name]=json.loads(blob)
    rows=groups['blind.json']+groups['extra-blind.json']
    assert [len(g) for g in groups.values()]==[56,11] and len({r['id'] for r in rows})==67
    assert all(set(r)=={'id','field','turns'} and r['field'] in LABELS and r['turns'] and all(set(t)=={'role','text'} and t['role'] in {'customer','agent'} and isinstance(t['text'],str) for t in r['turns']) for r in rows)
    return rows


def run(rows,endpoint,model,out):
    out.mkdir(parents=True,exist_ok=True)
    records=out/'records';records.mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        script=Path(__file__).resolve()
        manifest=dict(model=model,inputs=digest(packed(rows)),runner=digest(script.read_bytes()),
                      common=digest((script.parents[2]/'saas/model/native.py').read_bytes()))
        mp=out/'manifest.json'
        if mp.exists() and json.loads(mp.read_bytes())!=manifest: raise ValueError('Run fingerprint changed')
        atomic(mp,packed(manifest))
        results=[]
        for i,row in enumerate(rows):
            p=records/(digest(row['id'].encode())+'.json')
            req=payload(row,model); reqsha=digest(packed(req))
            r=json.loads(p.read_bytes()) if p.exists() else None
            if r and (r['id']!=row['id'] or r['request_sha256']!=reqsha): raise ValueError('Checkpoint mismatch')
            if not r or r['status']=='transport_error':
                attempts=r['attempts'] if r else []
                raw=None;start=time.monotonic();utc=datetime.now(timezone.utc).isoformat()
                for attempt in range(3):
                    a=time.monotonic()
                    try: raw=post(endpoint,req)
                    except (HTTPError,URLError,OSError,ValueError) as err:
                        code=getattr(err,'code',None)
                        attempts.append(dict(elapsed_s=time.monotonic()-a,error=type(err).__name__,http_status=code))
                        if code is not None and code<500 and code!=429: break
                        if attempt<2: time.sleep(2**attempt)
                        continue
                    attempts.append(dict(elapsed_s=time.monotonic()-a));break
                status,pred,valid=('transport_error',None,None) if raw is None else parse(raw,row)
                r=dict(id=row['id'],field=row['field'],prediction=pred,source_shape_valid=valid,status=status,raw=raw,
                       request_sha256=reqsha,attempts=attempts,started_at=utc,elapsed_s=time.monotonic()-start)
                atomic(p,packed(r))
                print(i+1,status,round(r['elapsed_s'],2),flush=True)
            results.append(r)
        atomic(out/'native.jsonl',b''.join(packed(r)+b'\n' for r in results))
        return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--endpoint',default='http://127.0.0.1:18084/v1/chat/completions')
    p.add_argument('--model',default='qwen3.8-27b')
    p.add_argument('--output',type=Path,default=BASE/'model')
    a=p.parse_args()
    if urlparse(a.endpoint).hostname not in {'localhost','127.0.0.1','::1'}: p.error('Only loopback serving is allowed')
    results=run(load(),a.endpoint,a.model,a.output)
    if any(r['status']=='transport_error' for r in results): raise SystemExit(2)
