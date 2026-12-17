"""Direct chat and the pinned actor wrapper over one local OpenAI-compatible endpoint."""
import argparse
import asyncio
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

import httpx
from agent.bounded_chat import BoundedThinkingChatOpenAI
from langsmith import tracing_context

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
UPSTREAM = '21e6de6be58c4aac9f5a2f6143f48958325c90df'
MODES = ('direct','bounded')


def source_constants(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SYSTEM,module.TOOL


SCENARIOS={
    'card':source_constants('card_contract',EXPERIMENTS/'native-call-probe/harness.py'),
    'nps':source_constants('nps_contract',EXPERIMENTS/'nps-attribution/survey.py'),
}


def telemetry(raw):
    choices=raw.get('choices') or []
    if not choices:
        return None
    c=choices[0]
    items=(c.get('logprobs') or {}).get('content') or []
    first=items[0] if items else None
    # Compare probabilities only if the generated first token is the call opener.
    # An opener in a private stage never supplies the public decision signal.
    margin=None
    if first and first.get('token')=='<tool_call>':
        alternatives=sorted((v['logprob'] for v in (first.get('top_logprobs') or [])),reverse=True)
        if len(alternatives)>=2:
            margin=alternatives[0]-alternatives[1]
    message=c['message']
    return dict(finish_reason=c.get('finish_reason'),usage=raw.get('usage'),
                tool_calls=len(message.get('tool_calls') or []),
                reasoning_length=len(message.get('reasoning_content') or ''),
                first_token=first,opening_margin=margin)


async def one(case,mode,url,model,budget,transport=None):
    domain=case['scenario']
    system,tool=SCENARIOS[domain]
    messages=[{'role':'system','content':system},*case['messages']]
    stages=[]
    started=time.monotonic()
    async def on_request(request):
        data=json.loads(await request.aread())
        stages.append(dict(stage='direct' if mode=='direct' else ('draft' if not stages else 'final'),
                           request=data))
    async def on_response(response):
        b=await response.aread()
        try:
            body=json.loads(b)
        except (ValueError,UnicodeDecodeError):
            body={'invalid_response_body':b.decode('utf-8',errors='replace')}
        stages[-1].update(http_status=response.status_code,response=body,
                          telemetry=telemetry(body) if response.is_success and isinstance(body,dict) else None)
    row=dict(id=case['id'],scenario=domain,mode=mode,model=model,thinking_budget=budget,stages=stages,
             status='failed',message=None,finish_reason=None)
    async with httpx.AsyncClient(timeout=180.,transport=transport,trust_env=False,
                                 event_hooks={'request':[on_request],'response':[on_response]}) as client:
        opts=dict(tools=[tool],tool_choice='auto',parallel_tool_calls=False,logprobs=True,top_logprobs=2)
        extra=dict(max_tokens=240,chat_template_kwargs={'enable_thinking':False})
        try:
            if mode=='direct':
                payload=dict(model=model,messages=messages,stream=False,temperature=0,seed=17,**opts,**extra)
                resp=await client.post(url+'/chat/completions',json=payload)
                resp.raise_for_status()
            else:
                actor=BoundedThinkingChatOpenAI(model=model,temperature=0,seed=17,thinking_budget=budget,
                          base_url=url,api_key='local-synthetic-only',http_async_client=client,
                          timeout=180,max_retries=0)
                with tracing_context(enabled=False):
                    public=await actor.ainvoke(messages,**opts,extra_body=extra)
                row['public_adapter_message']=public.model_dump(mode='json',exclude={'response_metadata','usage_metadata'})
            expected=1 if mode=='direct' else 2
            assert len(stages)==expected
            for event in stages:
                assert event['request']['tools']==[tool]
            final=stages[-1]['response']['choices'][0]
            row.update(status='ok',message=final['message'],finish_reason=final.get('finish_reason'))
            if mode=='bounded':
                # Raw wire payload remains available even when LangChain groups invalid calls.
                wire_calls=final['message'].get('tool_calls') or []
                assert len(wire_calls)==len(public.tool_calls)+len(public.invalid_tool_calls)
        except Exception as exc:
            row.update(status='failed',message=None,finish_reason=None,transport_error=type(exc).__name__,
                       error={'type':type(exc).__name__,'message':str(exc)[:650]})
    row['elapsed_seconds']=round(time.monotonic()-started,4)
    return row


async def run(args):
    url=args.url.rstrip('/')
    if urlparse(url).hostname not in {'localhost','127.0.0.1','::1'}:
        raise ValueError('Expected the local tunnel to the synthetic-only server')
    cases=[json.loads(l) for l in args.cases.read_text().splitlines()]
    assert len({c['id'] for c in cases})==len(cases)
    if args.smoke:
        cases=[next(c for c in cases if c['scenario']==scenario) for scenario in SCENARIOS]
    partial=args.output.with_suffix('.jsonl.part')
    if args.output.exists() or partial.exists():
        raise FileExistsError('Choose a fresh output path; retain partial traces of interrupted runs.')
    args.output.parent.mkdir(exist_ok=True,parents=True)
    semaphore=asyncio.Semaphore(args.concurrency)
    async def pair(i,c):
        async with semaphore:
            modes=MODES if i%2==0 else MODES[::-1]
            return [await one(c,m,url,args.model,args.budget) for m in modes]
    pending=[asyncio.create_task(pair(i,c)) for i,c in enumerate(cases)]
    counts=Counter()
    try:
        with partial.open('x') as out:
            for job in asyncio.as_completed(pending):
                for row in await job:
                    counts[row['mode'],row['status']]+=1
                    out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                out.flush()
        partial.rename(args.output)
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
    print(json.dumps({f'{mode}_{status}':n for (mode,status),n in counts.items()}),flush=True)
    return int(any(status!='ok' for _,status in counts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--url',default='http://127.0.0.1:18084/v1')
    p.add_argument('--model',required=True)
    p.add_argument('--budget',type=int,default=100)
    p.add_argument('--concurrency',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.concurrency<1: p.error('Positive concurrency required')
    sys.exit(asyncio.run(run(a)))
