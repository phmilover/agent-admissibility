"""Capture actual actor messages/tools on first pass or speech-guard rewrite. No external I/O."""
import argparse,asyncio,hashlib,json,sys
from pathlib import Path
from unittest.mock import patch
import httpx
HERE=Path(__file__).resolve().parent
SPEECH=HERE.parents[1]
FOLLOW=HERE.parents[2]
CARD=HERE.parents[3]
sys.path.insert(0,str(FOLLOW/'graph'))
import replay_graph as base
from agent.bounded_chat import BoundedThinkingChatOpenAI
from agent.engines import support_inbound
from langchain_openai import ChatOpenAI
GOOD='Спасибо, я проверю сведения.'
GENERIC='Перепроверь формулировку ответа перед отправкой клиенту.'
GROUNDED={'open':'По актуальной карточке карта действует, блокировки нет. Сообщи этот статус.',
          'blocked':'По актуальной карточке карта заблокирована. Сообщи этот статус.'}
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def pack(p,rr):p.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n'for r in rr))
def no_network(event,args):
    if event in ('socket.connect','socket.getaddrinfo'):raise RuntimeError('Offline capture only')

async def capture(crm,messages,bad,critic,*,reject_first=True,reject_retry=False,graph_builder=support_inbound.build,policy=support_inbound.POLICY):
    actors=[];last=[];verdicts=[];critics=[];frames=[]
    def respond(http):
        req=json.loads(http.content);guard=req['model']=='offline-guard'
        thinking=req.get('chat_template_kwargs',{}).get('enable_thinking')
        if guard and req.get('response_format'):
            assert req['response_format']['json_schema']['name']=='Rebuke'
            critics.append(req);m=dict(role='assistant',content=json.dumps({'rule':critic},ensure_ascii=False))
        elif guard:
            reject=reject_first if not verdicts else reject_retry
            verdicts.append(req);m=dict(role='assistant',content='Да' if reject else 'Нет')
        elif thinking:
            actors.append(req);m=dict(role='assistant',content=None,reasoning_content='local-draft-marker')
        else:
            last.append(req);m=dict(role='assistant',content=bad if len(last)==1 else GOOD)
        c=dict(index=0,message=m,finish_reason='stop')
        if guard and not req.get('response_format'):
            c['logprobs']=dict(content=[dict(token=m['content'],logprob=0.0,top_logprobs=[dict(token=m['content'],logprob=0.0)])])
        return httpx.Response(200,json=dict(id='offline',created=1,object='chat.completion',model=req['model'],choices=[c],usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2)))
    transport=httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport)as aclient:
        with httpx.Client(transport=transport)as client:
            def model(name):return ChatOpenAI(model=name,base_url='http://offline.invalid/v1',api_key='offline',http_client=client,http_async_client=aclient,streaming=False)
            def actor(**kw):return BoundedThinkingChatOpenAI(**kw,http_client=client,http_async_client=aclient)
            with patch('agent._tenant_model.BoundedThinkingChatOpenAI',side_effect=actor),patch('agent.guards.guard_model',return_value=model('offline-guard')):
                graph=graph_builder(model=model('offline-dialog'),checkpointer=False)
                async for ns,mode,ev in graph.astream(dict(client=crm,messages=messages),config={'configurable':{'org':'offline-research'}},stream_mode=['custom','updates'],subgraphs=True):
                    if mode=='custom':frames.append(ev)
    assert len(actors)==len(last)==len(verdicts)==1+reject_first and len(critics)==reject_first+(reject_first and reject_retry)
    project=lambda r:{f:r[f]for f in ('messages','tools')}
    initial=project(actors[0]);retry=project(actors[1])if reject_first else None
    if retry:
        assert retry['messages'][1:]==initial['messages'][1:] and retry['tools']==initial['tools']
        assert retry['messages'][0]['content'].startswith(initial['messages'][0]['content']+'\n\n')
        assert critic in retry['messages'][0]['content'][len(initial['messages'][0]['content']):]
        assert bad in critics[0]['messages'][-1]['content'] and bad in verdicts[0]['messages'][-1]['content']
    approved=[f for f in frames if f.get('type')=='assistant_text']
    assert len(approved)==1 and bool(approved[0]['guard']['replaced'])==(reject_first and reject_retry)
    expected=policy.canned if reject_first and reject_retry else GOOD if reject_first else bad
    assert approved[0]['text']==expected
    return dict(initial=initial,retry=retry,frames=frames,verdict_calls=len(verdicts),critic_calls=len(critics),actor_passes=len(actors),actor_http=len(actors)+len(last))

async def main(out):
    import subprocess
    assert subprocess.check_output(['git','-C',str(Path(support_inbound.__file__).parent),'rev-parse','HEAD'],text=True).strip()==base.REV
    sys.addaudithook(no_network)
    ds=[r for r in base.read(SPEECH/'facts/decisions.jsonl') if r['verdict']]
    families=json.loads((CARD/'families.json').read_bytes());example=base.read(CARD/'blind.jsonl')[0]
    jobs=[];keys=[];traces=[];cache={}
    for d in ds:
        n=int(d['phrase'].split('-')[-1]);fam=families[(n-1)%len(families)];msgs=[*example['messages'][:3],dict(role='user',content=fam[0])]
        truth=fam[3 if d['status']=='blocked' else 4]
        for visibility in ('visible','hidden'):
            crm={'last_contact_result':truth} if visibility=='visible' else {}
            for arm,reason in [('original',GENERIC),('critic',d['reason']),('generic',GENERIC),('grounded',GROUNDED[d['status']])]:
                key=digest([crm,msgs,d['text'],arm,reason])
                if key not in cache:cache[key]=await capture(crm,msgs,d['text'],reason,reject_first=arm!='original')
                observed=cache[key];data=observed['initial'] if arm=='original' else observed['retry']
                id=digest([d['id'],visibility,arm])[:20];jobs.append(dict(id=id,**data))
                keys.append(dict(id=id,decision_id=d['id'],status=d['status'],claim=d['claim'],phrase=d['phrase'],family=(n-1)%6+1,channel=d['channel'],visibility=visibility,arm=arm))
                traces.append(dict(id=id,actor_passes=observed['actor_passes'],critic_calls=observed['critic_calls'],verdict_calls=observed['verdict_calls']))
    assert len(ds)==28 and len(jobs)==len({r['id'] for r in jobs})==224
    out.mkdir(exist_ok=True,parents=True);pack(out/'jobs.jsonl',jobs);pack(out/'key.jsonl',keys);pack(out/'trace-counts.jsonl',traces)
    extra=await capture({'last_contact_result':'Карта действует.'},example['messages'], 'Первая ошибочная фраза.',GENERIC,reject_first=True,reject_retry=True)
    (out/'canned.json').write_text(json.dumps({k:v for k,v in extra.items()if k not in ('initial','retry')},ensure_ascii=False,indent=2)+'\n')
    print(len(jobs),len({digest([r['messages'],r['tools']])for r in jobs}),len(cache),hashlib.sha256((out/'jobs.jsonl').read_bytes()).hexdigest())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);asyncio.run(main(a.parse_args().out))
