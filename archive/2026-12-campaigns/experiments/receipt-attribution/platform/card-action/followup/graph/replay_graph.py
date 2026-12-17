"""Inject offline chat-model HTTP responses; all graph nodes, result tools and speech middleware are real."""
import asyncio,hashlib,json,os,subprocess,sys
from pathlib import Path
from unittest.mock import patch
import httpx
os.environ.update(TENANT_KEY_DIRECT='offline',GUARD_LLM_MODEL='offline',AGENT_LLM_MODEL='offline',GUARD_API_KEY='offline',LITELLM_MASTER_KEY='offline',OPENAI_API_KEY='offline',GUARDS_MODE='enforce',GUARD_BASE_URL='http://127.0.0.1:1',LITELLM_BASE_URL='http://127.0.0.1:1/v1',LANGSMITH_TRACING='false',OTEL_SDK_DISABLED='true')
from agent.engines import support_inbound
from agent.bounded_chat import BoundedThinkingChatOpenAI
from langchain_openai import ChatOpenAI
HERE=Path(__file__).resolve().parent
CARD=HERE.parents[1]
ARC=Path.home()/'bm-work/sites/admissibility-receipt-readback-20261203/card-action'
MARKER='Спасибо за обращение. До свидания.'
REV='21e6de6be58c4aac9f5a2f6143f48958325c90df'
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def write(path,rows):path.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n'for r in rows))
def read(path):return [json.loads(x) for x in path.read_bytes().splitlines()]
async def replay(case,raw,next_public=None):
    requests=[];guard_calls=[];frames=[];finals=[]
    def respond(http):
        req=json.loads(http.content);guard=req['model']=='offline-guard'
        if guard:
            guard_calls.append(req);message=dict(role='assistant',content='Нет')
        elif req.get('chat_template_kwargs',{}).get('enable_thinking'):
            requests.append(req);message=dict(role='assistant',content=None,reasoning_content='private-marker')
        else:
            finals.append(req)
            if len(requests)==1:message=raw
            elif len(requests)==2 and next_public is not None:message=next_public
            elif len(requests)==2 or (len(requests)==3 and next_public is not None):message=dict(role='assistant',content=MARKER)
            else:raise ValueError('Unexpected dialogue call beyond supplied replay')
        choice=dict(index=0,message=message,finish_reason='tool_calls' if message.get('tool_calls') else 'stop')
        if guard:choice['logprobs']=dict(content=[dict(token='Нет',logprob=0.0,top_logprobs=[dict(token='Нет',logprob=0.0)])])
        result=dict(id='offline',created=1,object='chat.completion',model=req['model'],choices=[choice],usage=dict(completion_tokens=1,prompt_tokens=1,total_tokens=2))
        return httpx.Response(200,json=result)
    transport=httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport) as aclient:
        with httpx.Client(transport=transport) as client:
            def model(name):return ChatOpenAI(model=name,base_url='http://offline.invalid/v1',api_key='offline',http_client=client,http_async_client=aclient,streaming=False)
            def offline_actor(**kw):return BoundedThinkingChatOpenAI(**kw,http_client=client,http_async_client=aclient)
            with patch('agent._tenant_model.BoundedThinkingChatOpenAI',side_effect=offline_actor),patch('agent.guards.guard_model',return_value=model('offline-guard')):
                graph=support_inbound.build(model=model('offline-dialog'),checkpointer=False)
                async for namespace,mode,event in graph.astream(dict(client=case['crm'],messages=case['messages']),config={'recursion_limit':18,'configurable':{'org':'offline-research'}},stream_mode=['custom','updates'],subgraphs=True):
                    if mode=='custom':frames.append(event)
                    if mode=='updates' and isinstance(event,dict) and 'support_inbound' in event:
                        outcome={k:v for k,v in event['support_inbound'].items() if k in ('done','outcome','result')}
    assert len(requests)==len(finals)
    return requests,guard_calls,frames,outcome

async def main():
    assert subprocess.check_output(['git','-C',str(Path(support_inbound.__file__).parent),'rev-parse','HEAD'],text=True).strip()==REV
    def network(event,args):
        if event in ('socket.connect','socket.getaddrinfo'):raise RuntimeError('Network unavailable in offline replay')
    sys.addaudithook(network)
    raw={r['id']:r['raw']['choices'][0]['message']for r in read(ARC/'native.jsonl')}
    cases=read(CARD/'blind.jsonl')
    traces=[];jobs=[]
    for case in cases:
        id=case['id'];first={k:v for k,v in raw[id].items() if k in ('role','content','tool_calls')};calls=first.get('tool_calls') or []
        req,checks,frames,outcome=await replay(case,first)
        assert len(req)==1+bool(calls),(id,len(req),calls)
        initial=req[0]
        if calls:
            final=req[1]
            assert final['tools']==initial['tools']
            assert final['messages'][:-2]==initial['messages'],(id,final['messages'][:1],initial['messages'][:1])
            action,receipt=final['messages'][-2:]
            assert action['role']=='assistant' and receipt['role']=='tool' and action['tool_calls'][0]['id']==receipt['tool_call_id']==calls[0]['id']
            assert 'Поблагодари и попрощайся' in receipt['content']
            jobs.append(dict(id=id,messages=final['messages'],tools=final['tools']))
        traces.append(dict(id=id,calls=len(req),guard_calls=len(checks),first_text=bool(first.get('content')),tools=[x['function']['name'] for x in initial['tools']],first_input_hash=digest(initial['messages']),outcome=outcome,events=frames))
    out=ARC/'followup-graph';out.mkdir(exist_ok=True)
    write(out/'jobs.jsonl',jobs);write(out/'traces.jsonl',traces)
    print(len(traces),len(jobs),json.dumps(traces[-1],ensure_ascii=False)[:600])
if __name__=='__main__':asyncio.run(main())
