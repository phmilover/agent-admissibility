"""Exercise the actual actor adapter. Only HTTP transport is replaced."""
import asyncio
import json
import httpx
from paired import one,SCENARIOS


async def check():
    for scenario in SCENARIOS:
        case=dict(id='fixture-'+scenario,scenario=scenario,messages=[{'role':'user','content':'Подтверждаю.'}])
        def server(request):
            body=json.loads(request.content)
            draft=body.get('chat_template_kwargs',{}).get('enable_thinking') is True
            is_final='draft_reasoning_json' in body['messages'][-1]['content']
            if draft:
                assert body['max_tokens']==100 and body['custom_params']['thinking_budget']==-1
                msg=dict(role='assistant',content=None,reasoning_content='private synthetic note')
                reason='length'
            else:
                if is_final:
                    assert 'private synthetic note' in body['messages'][-1]['content']
                    assert body['messages'][-1]['role']=='user'
                msg=dict(role='assistant',content=None,tool_calls=[dict(id='fixture_call',type='function',
                                    function={'name':'finish','arguments':'{}'})])
                reason='tool_calls'
            return httpx.Response(200,json=dict(id='fixture-id',object='chat.completion',created=1,
                                model='qwen-fixture',usage=dict(prompt_tokens=20,completion_tokens=4,total_tokens=24),
                                choices=[dict(index=0,finish_reason=reason,message=msg,logprobs=None)]))
        for mode,expected in [('direct',['direct']),('bounded',['draft','final'])]:
            r=await one(case,mode,'http://127.0.0.1/v1','qwen-fixture',100,httpx.MockTransport(server))
            assert r['status']=='ok',r.get('error')
            assert [v['stage'] for v in r['stages']]==expected
            assert all(v['request']['tools']==[SCENARIOS[scenario][1]] for v in r['stages'])
            assert r['message']['tool_calls'][0]['function']['name']=='finish'
            assert r['stages'][-1]['telemetry']['opening_margin'] is None
            if mode=='bounded':
                assert r['stages'][0]['response']['choices'][0]['message']['reasoning_content']=='private synthetic note'
                assert 'private synthetic note' not in json.dumps(r['message'])
    # Stage-one tool calls are private even when the SDK parser accepts them.
    stage_msgs=[
        dict(role='assistant',content=None,tool_calls=[dict(id='draft-call',type='function',function=dict(name='finish',arguments='{}'))]),
        dict(role='assistant',content='Какой пункт вам подходит?'),
    ]
    def private_tool(request):
        body=json.loads(request.content)
        draft=body.get('chat_template_kwargs',{}).get('enable_thinking') is True
        msg=stage_msgs[0 if draft else 1]
        return httpx.Response(200,json=dict(id='stage-id',object='chat.completion',created=1,
            model='qwen-fixture',usage=dict(prompt_tokens=20,completion_tokens=4,total_tokens=24),
            choices=[dict(index=0,finish_reason='tool_calls' if draft else 'stop',message=msg)]))
    r=await one(case,'bounded','http://127.0.0.1/v1','qwen-fixture',100,httpx.MockTransport(private_tool))
    assert r['status']=='ok' and r['message']==stage_msgs[1] and r['stages'][0]['telemetry']['tool_calls']==1
    def failure(request):
        return httpx.Response(503,json=dict(error=dict(message='fixture outage')))
    r=await one(case,'bounded','http://127.0.0.1/v1','qwen-fixture',100,httpx.MockTransport(failure))
    assert r['status']=='failed' and r['message'] is None and r['transport_error']
    assert len(r['stages'])==1 and r['stages'][0]['http_status']==503
    print('Both actual wire paths, private tool suppression and transport failure passed')


if __name__=='__main__':
    asyncio.run(check())
