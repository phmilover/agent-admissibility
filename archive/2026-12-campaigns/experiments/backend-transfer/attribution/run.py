"""Teacher-force a candidate on SGLang and verify the scored input token ID."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from urllib.request import Request,urlopen
from urllib.parse import urlparse
from urllib.error import HTTPError
from prepare import ROOT,read,write
sys.path.insert(0,str(ROOT.parent.parent/'nps-attribution'))
from survey import SYSTEM,TOOL

REVISION='c3a462cc3d38cf351f3b26cbd763469eeb74ef81'
MASK='[Реплика клиента не расшифрована.]'
PREFIXES={'json':'<tool_call>\n{"name": "finish", "arguments": {"score": ',
          'xml':'<tool_call>\n<function=finish>\n<parameter=score>\n'}

def id_hash(ids):
    return sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def manifests(tok,server_context=None):
    options={r['id']:r['options'] for r in read(ROOT/'candidate-pairs.jsonl')}
    jobs={};lookups={}
    for c in read(ROOT/'diagnostic-cases.jsonl'):
        task={'id':c['id'],'options':options[c['id']],'variants':{}}
        for tag,mask in [('full',None),('last',-1),('early',1)]:
            msgs=[dict(t) for t in c['messages']]
            if mask is not None:
                assert msgs[mask]['role']=='user'
                msgs[mask]['content']=MASK
            rendered=tok.apply_chat_template([dict(role='system',content=SYSTEM),*msgs],
                     tools=[TOOL],add_generation_prompt=True,enable_thinking=False,tokenize=False)
            encode=lambda text:tok.encode(text,add_special_tokens=False)
            local=encode(rendered)
            ctx=server_context(msgs) if server_context else local
            entry={'context_tokens':len(ctx),'context_sha256':id_hash(ctx),'local_sha256':id_hash(local),
                   'server_rendered':server_context is not None,'jobs':{}}
            for form,prefix in PREFIXES.items():
                stem=ctx+encode(prefix)
                assert local+encode(prefix)==encode(rendered+prefix), 'retokenized prompt/prefix boundary'
                spec=[]
                for value in options[c['id']]:
                    suffix=encode(prefix+str(value))
                    assert suffix[:-1]==encode(prefix), 'numeric candidate must add exactly one token'
                    seq=ctx+suffix
                    key=id_hash(seq)
                    jobs.setdefault(key,seq)
                    spec.append(key)
                entry['jobs'][form]=spec
            task['variants'][tag]=entry
        lookups[c['id']]=task
    return jobs,lookups

def post(base,path,data):
    r=Request(base.rstrip('/')+path,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urlopen(r,timeout=150) as resp:
        return json.load(resp)

def server_renderer(url):
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def tokenize(serialized):
        req={'model':'qwen3.8-27b','messages':[{'role':'system','content':SYSTEM},*json.loads(serialized)],
             'tools':[TOOL],'tool_choice':'auto','parallel_tool_calls':False,
             'chat_template_kwargs':{'enable_thinking':False}}
        ret=post(url,'/v1/tokenize',req)
        ids=ret['tokens']
        if not ids or not all(type(v) is int for v in ids) or ret['count']!=len(ids):
            raise ValueError('Malformed server-rendered token list')
        return ids
    renderer=lambda messages:tokenize(json.dumps(messages,ensure_ascii=False))
    try:
        renderer(read(ROOT/'diagnostic-cases.jsonl')[0]['messages'])
    except HTTPError as exc:
        if exc.code not in (400,404,405,422):
            raise
        print(f'Chat /v1/tokenize unavailable ({exc.code}); using pinned local template',flush=True)
        return None
    return renderer

def score(base,seq):
    payload=dict(input_ids=seq,sampling_params={'temperature':1,'max_new_tokens':1,'top_p':1.0,'top_k':-1},
                 return_logprob=True,logprob_start_len=len(seq)-2)
    raw=post(base,'/generate',payload)
    meta=raw['meta_info']
    if meta['prompt_tokens']!=len(seq):
        raise ValueError('server prompt length mismatch')
    values=meta['input_token_logprobs']
    if not values or values[-1][1]!=seq[-1] or not isinstance(values[-1][0],(int,float)) or not math.isfinite(values[-1][0]):
        raise ValueError(f'Candidate score missing, expected {seq[-1]}, got {values!r}')
    return {'token':seq[-1],'logp':values[-1][0],'prompt_tokens':meta['prompt_tokens']}

def score_api(base,seq):
    payload=dict(model='qwen3.8-27b',query=[],items=[seq[:-1]],label_token_ids=[seq[-1]],
                 return_token_logprobs=True,apply_softmax=False)
    raw=post(base,'/v1/score',payload)
    logp=raw['token_logprobs'][0][0]
    if not isinstance(logp,(int,float)) or not math.isfinite(logp) or logp>0:
        raise ValueError(f'Invalid full-vocabulary candidate logp {logp!r}')
    return {'token':seq[-1],'logp':logp,'prompt_tokens':len(seq)}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--url',default='http://127.0.0.1:18084')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--method',choices=['generate','score'],default='generate')
    args=parser.parse_args()
    if urlparse(args.url).hostname not in {'localhost','127.0.0.1','::1'}:
        raise ValueError('Use the isolated local inference tunnel')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    renderer=None if args.dry_run else server_renderer(args.url)
    jobs,lookups=manifests(tok,renderer)
    print(f'{len(lookups)} cases, {len(jobs)} distinct teacher-forced sequences',flush=True)
    if args.dry_run:return
    if args.out.exists():raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    part=args.out.with_suffix('.'+args.method+'.requests.part')
    measure=score if args.method=='generate' else score_api
    scores={r['sha']:r for r in read(part)} if part.exists() else {}
    if not scores.keys()<=jobs.keys():raise ValueError('Partial result belongs to another manifest')
    remaining=[k for k in jobs if k not in scores]
    with part.open('a') as f,ThreadPoolExecutor(args.workers) as pool:
        for i,(k,result) in enumerate(zip(remaining,pool.map(lambda k:measure(args.url,jobs[k]),remaining),strict=True)):
            record={'sha':k,**result};scores[k]=record
            f.write(json.dumps(record)+'\n');f.flush()
            if i%50==0:print(f'finished {len(scores)}/{len(jobs)}',flush=True)
    outputs=[]
    for case in lookups.values():
        for variant in case['variants'].values():
            variant['scores']={f:[scores[k]['logp'] for k in keys] for f,keys in variant['jobs'].items()}
        outputs.append(case)
    write(args.out,outputs)
    part.rename(args.out.with_suffix('.requests.jsonl'))
    metadata={'revision':REVISION,'n':len(outputs),'jobs':len(jobs),'prefixes':PREFIXES,
              'tokenizer_files':{p.name:sha256(p.read_bytes()).hexdigest() for p in args.tokenizer.iterdir() if p.is_file()},
              'method':args.method,'logprob':'full vocabulary, input final token or v1/score nominated label'}
    args.out.with_suffix('.meta.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':main()
