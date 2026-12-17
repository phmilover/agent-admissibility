"""Public spoken-turn evidence extractor for a customer's MMS sending status."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'saas/model'))
from native import atomic, digest, packed, post

BASE=Path.home()/'bm-work/sites/admissibility-external-support-tau2-20261203'
SHA='79ba5c51c81496f104b16386236e59782c6d7d351a6742135c6bf73be1522db0'
LABELS=['working','failing','unknown']
SYSTEM="""Read this completed synthetic support transcript as evidence only. Record the customer's final reported ability to send an MMS (multimedia, picture or group MMS message). A working internet connection, SMS, receiving pictures, restart, icon, signal, or agent diagnosis alone does not establish MMS sending status.

working: the customer clearly reports actually sending an MMS successfully. failing: the customer explicitly reports that sending MMS is still failing. A short reply confirming a just-requested MMS test can be sufficient if the immediate context is unambiguous. An opening complaint does not carry forward across a later attempted remedy without a new report. A later attempted remedy or test whose result has not been reported supersedes the earlier observation; merely discussing an option does not. unknown: no current unambiguous customer report. A promise to test, gratitude or an agent's own statement does not confirm the customer's result. Judge reported experience only; you cannot observe the device or run a tool.

For working or failing give the 1-based position of the latest customer turn that explicitly supports this conclusion and a short exact, contiguous substring of that turn. For unknown return null for source_turn and an empty string for quote. Submit one record_review call."""


def body(turns,model):
    fields={'customer_reported_mms':{'type':'string','enum':LABELS},
            'source_turn':{'type':['integer','null']},'quote':{'type':'string'}}
    tool={'name':'record_review','description':'Record only the customer-reported MMS sending status.',
          'parameters':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}
    transcript=[dict(turn=i,**t) for i,t in enumerate(turns,1)]
    return dict(model=model,messages=[dict(role='system',content=SYSTEM),dict(role='user',content=packed(transcript).decode())],
                temperature=0,top_p=1,max_tokens=256,chat_template_kwargs={'enable_thinking':False},
                tools=[dict(type='function',function=tool)],tool_choice=dict(type='function',function={'name':'record_review'}))


def parse(raw,turns):
    try:
        [choice]=raw['choices']
        if choice['finish_reason']=='length': return 'truncated',None,None
        calls=choice['message'].get('tool_calls') or []
        if len(calls)!=1 or calls[0]['function']['name']!='record_review': return 'invalid_call',None,None
        pred=json.loads(calls[0]['function']['arguments'])
        if set(pred)!={'customer_reported_mms','source_turn','quote'}: return 'invalid_fields',None,None
        label,n,q=pred['customer_reported_mms'],pred['source_turn'],pred['quote']
        if label not in LABELS or not isinstance(q,str) or (n is not None and type(n) is not int):
            return 'invalid_fields',None,None
        if label=='unknown': valid=n is None and q==''
        else: valid=(n is not None and 1<=n<=len(turns) and turns[n-1]['role']=='customer'
                     and bool(q.strip()) and q in turns[n-1]['text'])
        return 'ok',pred,valid
    except (ValueError,TypeError,KeyError,IndexError):
        return 'invalid_response',None,None


def process(row,endpoint,model):
    req=body(row['turns'],model)
    attempts=[]
    raw=None
    for i in range(3):
        start=time.monotonic()
        try:
            raw=post(endpoint,req)
        except (HTTPError,URLError,OSError,ValueError) as err:
            code=getattr(err,'code',None)
            attempts.append(dict(elapsed_s=time.monotonic()-start,error=type(err).__name__,http_status=code))
            if code is not None and code<500 and code!=429: break
            if i<2: time.sleep(2**i)
            continue
        attempts.append(dict(elapsed_s=time.monotonic()-start))
        break
    status,pred,source_ok=('transport_error',None,None) if raw is None else parse(raw,row['turns'])
    return dict(status=status,prediction=pred,source_shape_valid=source_ok,attempts=attempts,raw=raw)


def run(rows,endpoint,model,out):
    out.mkdir(parents=True,exist_ok=True)
    records=out/'records';records.mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        script=Path(__file__)
        manifest=dict(n=len(rows),model=model,input_sha256=digest(packed(rows)),extract_sha256=digest(script.read_bytes()),
                      common_sha256=digest((script.resolve().parents[2]/'saas/model/native.py').read_bytes()))
        mp=out/'manifest.json'
        if mp.exists() and json.loads(mp.read_bytes())!=manifest: raise ValueError('Run inputs or code changed')
        atomic(mp,packed(manifest))
        results=[]
        for i,row in enumerate(rows):
            p=records/(digest(row['id'].encode())+'.json')
            reqsha=digest(packed(body(row['turns'],model)))
            old=json.loads(p.read_bytes()) if p.exists() else None
            if old and (old['id']!=row['id'] or old['request_sha256']!=reqsha): raise ValueError('Checkpoint mismatch')
            if not old or old['status']=='transport_error':
                start=time.monotonic(); utc=datetime.now(timezone.utc).isoformat()
                r=process(row,endpoint,model)
                if old: r['attempts']=old['attempts']+r['attempts']
                old=dict(id=row['id'],request_sha256=reqsha,started_at=utc,elapsed_s=time.monotonic()-start,**r)
                atomic(p,packed(old))
                print(i+1,old['status'],round(old['elapsed_s'],2),flush=True)
            results.append(old)
        atomic(out/'native.jsonl',b''.join(packed(r)+b'\n' for r in results))
        return results


def load():
    blob=(BASE/'blind.jsonl').read_bytes()
    assert digest(blob)==SHA
    rows=list(map(json.loads,blob.splitlines()))
    assert len(rows)==len({r['id'] for r in rows})==196
    assert all(set(r)=={'id','turns'} and r['turns'] and all(set(t)=={'role','text'} and t['role'] in {'agent','customer'} and isinstance(t['text'],str) for t in r['turns']) for r in rows)
    # Detect common credential formats, never print the matched value.
    credential=re.compile(r'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|\bAKIA[A-Z0-9]{16}\b|\bsk-[A-Za-z0-9_-]{32,}|\bgh[pousr]_[A-Za-z0-9]{30,}')
    if any(credential.search(t['text']) for row in rows for t in row['turns']): raise ValueError('Credential-like string in public turns')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--endpoint',default='http://127.0.0.1:18084/v1/chat/completions')
    parser.add_argument('--model',default='qwen3.8-27b')
    parser.add_argument('--output',type=Path,default=BASE/'model')
    args=parser.parse_args()
    if urlparse(args.endpoint).hostname not in {'localhost','127.0.0.1','::1'}: parser.error('Loopback only')
    rows=run(load(),args.endpoint,args.model,args.output)
    if any(r['status']=='transport_error' for r in rows): raise SystemExit(2)
