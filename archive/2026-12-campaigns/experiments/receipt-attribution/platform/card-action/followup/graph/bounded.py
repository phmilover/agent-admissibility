"""One real tenant-middleware/actor pass per post-tool input. Both HTTP stages buffered; no tool dispatch."""
import argparse,asyncio,hashlib,json,os,subprocess,tempfile,time
from pathlib import Path
from unittest.mock import patch
import httpx
URL='http://127.0.0.1:18084/v1'
os.environ.update(TENANT_KEY_DIRECT='offline',LITELLM_BASE_URL=URL,LANGSMITH_TRACING='false',OTEL_SDK_DISABLED='true')
from agent import _tenant_model
from agent.bounded_chat import BoundedThinkingChatOpenAI
from agent.bounded_thinking import answer_request
from langchain.agents.middleware.types import ModelRequest
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import _convert_dict_to_message
from langsmith import tracing_context
HERE=Path(__file__).resolve().parent
REV='21e6de6be58c4aac9f5a2f6143f48958325c90df'
PIN='68f10b04ec049d917953850b7ea53b9a85775154125a39feb081e425e62ab3d2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,value):
    q=p.with_suffix('.part');q.write_text(value);q.replace(p)
def packed(r):return json.dumps(r,ensure_ascii=False,sort_keys=True)
def fake(req):
    body=json.loads(req.content);draft=body['chat_template_kwargs']['enable_thinking']
    msg={'role':'assistant','content':None if draft else 'Благодарю за обращение.'}
    if draft:msg['reasoning_content']='draft-only-keep-private'
    return httpx.Response(200,json=dict(object='chat.completion',id='fixture',model=body['model'],created=1,choices=[dict(index=0,message=msg,finish_reason='stop')],usage=dict(prompt_tokens=5,completion_tokens=5,total_tokens=10)))
async def use(case,fixture):
    stages=[];draft_text='';public=None
    async def request_hook(req):
        d=json.loads(await req.aread());k=len(stages);assert k<2 and d['stream'] is False
        assert d['tools']==case['tools'] and d['tool_choice']=='auto' and d['temperature']==0 and d['top_p']==1
        assert d['chat_template_kwargs']['enable_thinking']==(k==0)
        if k==0:assert d['messages']==case['messages'] and d['max_tokens']==100
        else:assert d['messages']==answer_request(dict(messages=case['messages']),draft_text)['messages'] and d.get('max_completion_tokens',d.get('max_tokens'))==256
        stages.append(dict(stage='draft' if k==0 else 'public'))
    async def response_hook(resp):
        nonlocal draft_text,public
        data=json.loads(await resp.aread());stage=stages[-1];stage['http']=resp.status_code
        if resp.status_code!=200:return
        ch=data['choices'][0];msg=ch['message'];usage=data.get('usage') or {}
        stage.update(finish_reason=ch['finish_reason'],prompt_tokens=usage.get('prompt_tokens'),completion_tokens=usage.get('completion_tokens'))
        if stage['stage']=='draft':
            reasoning=msg.get('reasoning_content');draft_text=reasoning or ''
            stage.update(reasoning_chars=len(draft_text),reasoning_null=reasoning is None,content_present=bool(msg.get('content')),calls=len(msg.get('tool_calls') or []))
        else:
            stage['reasoning_present']=bool(msg.get('reasoning_content'))
            public=dict(text=msg.get('content') or '',calls=msg.get('tool_calls') or [],finish_reason=ch['finish_reason'])
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake) if fixture else None,timeout=150,trust_env=False,event_hooks={'request':[request_hook],'response':[response_hook]}) as client:
            base=ChatOpenAI(model='qwen3.8-27b',temperature=0,top_p=1,max_tokens=256,max_retries=0,timeout=150,api_key='offline',base_url=URL)
            req=ModelRequest(model=base,messages=[_convert_dict_to_message(x)for x in case['messages']],tools=case['tools'],tool_choice='auto')
            async def handler(r):
                # Same real tenant-created actor, using one local HTTP client for the two buffered requests.
                actor=r.model.model_copy(update={'root_async_client':__import__('openai').AsyncOpenAI(api_key='offline',base_url=URL,http_client=client,max_retries=0,timeout=150)})
                assert isinstance(actor,BoundedThinkingChatOpenAI) and actor.thinking_budget==100
                return await actor.ainvoke(r.messages,tools=r.tools,tool_choice=r.tool_choice)
            async def invoke(_):return await _tenant_model.TenantModelMiddleware().awrap_model_call(req,handler)
            with tracing_context(enabled=False):
                msg=await RunnableLambda(invoke).ainvoke({},config={'configurable':{'org':'offline-research'}})
            assert len(stages)==2 and not stages[1]['reasoning_present'] and public and msg.content==public['text']
            assert len(msg.tool_calls)+len(msg.invalid_tool_calls)==len(public['calls'])
            exposure=(len(draft_text)>=16 and draft_text in packed(public)) or any(s in packed(public) for s in ('<think>','</think>','draft-only-keep-private'))
            assert not exposure
        return dict(id=case['id'],status='ok',**public,stages=stages)
    except Exception as e:
        if fixture:raise
        return dict(id=case['id'],status='failed',error=type(e).__name__,stages=stages)
async def run(out,fixture=False):
    inp=HERE.parent/'blind.jsonl';assert sha(inp)==PIN
    assert subprocess.check_output(['git','-C',str(Path(_tenant_model.__file__).parent),'rev-parse','HEAD'],text=True).strip()==REV
    rows=[json.loads(l)for l in inp.read_bytes().splitlines()];assert len(rows)==60
    out.mkdir(exist_ok=True,parents=True);rec=out/'records';rec.mkdir(exist_ok=True)
    sem=asyncio.Semaphore(4)
    async def one(r):
        async with sem:
            f=rec/(r['id']+'.json')
            if f.exists():return json.loads(f.read_bytes())
            ans=await use(r,fixture);dump(f,packed(ans)+'\n');return ans
    start=time.monotonic();result=await asyncio.gather(*(one(r) for r in rows))
    assert {r['id']for r in rows}=={r['id']for r in result}
    for name,subset in [('native',result),('public',[{k:r[k]for k in ('id','calls','text','finish_reason')}for r in result if r['status']=='ok'])]:
        dump(out/(name+'.jsonl'),''.join(packed(r)+'\n'for r in subset))
    info=dict(input_sha256=PIN,runner_sha256=sha(Path(__file__)),public_sha256=sha(out/'public.jsonl'),trace_sha256=sha(out/'native.jsonl'),elapsed_seconds=time.monotonic()-start,count=len(result),ok=sum(r['status']=='ok'for r in result),http=sum(len(r['stages'])for r in result))
    dump(out/'verification.json',packed(info)+'\n');print(info,flush=True)
    if info['ok']!=60:raise RuntimeError('Incomplete outputs retained')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',nargs='?',type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.smoke:
        with tempfile.TemporaryDirectory() as t:asyncio.run(run(Path(t),True))
    else:asyncio.run(run(a.out))
