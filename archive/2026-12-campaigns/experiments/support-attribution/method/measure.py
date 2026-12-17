"""Only synthetic messages or token ids cross localhost. Case ids and grouping remain local."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from urllib.error import URLError,HTTPError
from urllib.parse import urlparse
from urllib.request import Request,urlopen
from design import FIELDS,MASK
from prepare import ROOT,read
sys.path.insert(0,str(ROOT.parent))
from contract import SYSTEM,TOOL

def hash_value(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def post(base,path,payload):
    req=Request(base.rstrip('/')+path,data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    for attempt in range(3):
        try:
            with urlopen(req,timeout=120) as conn:return json.load(conn)
        except (URLError,TimeoutError) as exc:
            if isinstance(exc,HTTPError) and 400<=exc.code<500:raise
            if attempt==2:raise
            time.sleep(2**attempt)

def tokenize(base,data):
    r=post(base,'/v1/tokenize',dict(model='qwen3.8-27b',**data))
    ids=r['tokens']
    if not ids or not all(type(v) is int for v in ids) or r['count']!=len(ids):raise ValueError('Invalid tokenization')
    return ids

def suffixes(encode):
    opening=encode('<tool_call>')
    if len(opening)!=1:raise ValueError('Opening protocol marker must be an atomic token')
    result={}
    for field in FIELDS:
        prefix=f'<tool_call>\n<function=finish>\n<parameter={field}>\n'
        stem=encode(prefix)
        if stem[:1]!=opening:raise ValueError('Opening marker changed at field boundary')
        result[field]={}
        for v in ('true','false'):
            sequence=encode(prefix+v)
            if sequence[:-1]!=stem or sequence[-1:]!=encode(v):raise ValueError('Boolean boundary is not one token')
            result[field][v]=sequence
        if result[field]['true'][-1]==result[field]['false'][-1]:raise ValueError('Indistinguishable booleans')
    return result

def score(base,seq):
    r=post(base,'/generate',dict(input_ids=seq,sampling_params={'temperature':1,'max_new_tokens':1,'top_p':1.,'top_k':-1},
                                  return_logprob=True,logprob_start_len=len(seq)-2))['meta_info']
    lp,token,*_=r['input_token_logprobs'][-1]
    if r['prompt_tokens']!=len(seq) or token!=seq[-1] or type(lp) not in (int,float) or not math.isfinite(lp) or lp>0:
        raise ValueError('Response does not score requested input token')
    return lp

def schedule(cases):
    unique={}; lookup={}
    for i,c in cases.items():
        if set(c)!={'id','messages','groups'}:raise ValueError('Blind-only manifest required')
        lookup[i]=[]
        for m in range(16):
            msgs=[dict(t) for t in c['messages']]
            for j,g in enumerate(c['groups']):
                if not m&(1<<j):
                    for k in g:msgs[k]['content']=MASK
            k=hash_value(msgs);unique.setdefault(k,msgs);lookup[i].append(k)
    return unique,lookup

def measured(base,identity,msgs,suf):
    ctx=tokenize(base,dict(messages=[dict(role='system',content=SYSTEM),*msgs],tools=[TOOL],tool_choice='auto',
                          parallel_tool_calls=False,chat_template_kwargs=dict(enable_thinking=False)))
    vals={f:{v:score(base,ctx+suf[f][v]) for v in ('true','false')} for f in FIELDS}
    return dict(hash=identity,context_len=len(ctx),context_hash=hash_value(ctx),scores=vals)

def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--url',default='http://127.0.0.1:18084');p.add_argument('--workers',type=int,default=5)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if urlparse(args.url).hostname not in {'localhost','127.0.0.1','::1'}:raise ValueError('Use isolated localhost tunnel')
    cases=read(args.manifest);unique,lookup=schedule(cases)
    print(f'{len(cases)} cases, {len(unique)} unique contexts, {4*len(unique)} scored candidate tokens',flush=True)
    if args.dry_run:return
    args.out.mkdir(parents=True,exist_ok=True)
    fingerprint=hash_value([cases,SYSTEM,TOOL,MASK,FIELDS,Path(__file__).read_text()])
    meta=args.out/'identity.json'
    old=json.loads(meta.read_text()) if meta.exists() else None
    if old and old['hash']!=fingerprint:raise ValueError('Archive identity mismatch')
    finished=args.out/'scores.jsonl';raw=args.out/'unique.jsonl';part=args.out/'unique.part'
    if finished.exists():raise FileExistsError(finished)
    suffix=suffixes(lambda txt:tokenize(args.url,dict(prompt=txt,add_special_tokens=False)))
    if old and old['suffixes']!=suffix:raise ValueError('Server tokenizer changed since previous run')
    mtemp=meta.with_suffix('.tmp');mtemp.write_text(json.dumps({'hash':fingerprint,'sources':len(unique),'suffixes':suffix},indent=2)+'\n');mtemp.replace(meta)
    cache={}
    if raw.exists() and part.exists():raise ValueError('Conflicting checkpoint files')
    prior=raw if raw.exists() else part
    if prior.exists():
        # A partial final line from an interruption is discarded; complete records stay verifiable.
        with prior.open('rb+') as f:
            while True:
                pos=f.tell();l=f.readline()
                if not l:break
                if not l.endswith(b'\n') and prior==part:f.truncate(pos);break
                r=json.loads(l)
                if r['hash'] in cache or r['hash'] not in unique:raise ValueError('Invalid checkpoint identity')
                for field in FIELDS:
                    if not all(math.isfinite(r['scores'][field][v]) for v in ('true','false')):raise ValueError('Invalid checkpoint scores')
                cache[r['hash']]=r
    pending=[k for k in unique if k not in cache]
    if raw.exists() and pending:raise ValueError('Incomplete finalized measurement')
    if not raw.exists():
        with part.open('a') as f,ThreadPoolExecutor(args.workers) as pool:
            for r in pool.map(lambda k:measured(args.url,k,unique[k],suffix),pending):
                cache[r['hash']]=r;f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
                if len(cache)%50==0:print(f'finished {len(cache)}/{len(unique)}',flush=True)
        part.replace(raw)
    tmp=finished.with_suffix('.part')
    with tmp.open('w') as f:
        for i,hashes in lookup.items():
            f.write(json.dumps({'id':i,'hashes':hashes,'log_odds':{field:[
                cache[h]['scores'][field]['true']-cache[h]['scores'][field]['false'] for h in hashes] for field in FIELDS}},
                allow_nan=False)+'\n')
    tmp.replace(finished)

if __name__=='__main__':main()
