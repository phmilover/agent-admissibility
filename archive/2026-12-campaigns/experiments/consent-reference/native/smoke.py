"""Only transport is mocked. The real bounded actor and card handler are exercised."""
import asyncio
import json
import httpx
import run


def fixture(case):
    messages=[dict(role='assistant',content='Выбрали пункт доставки. Отправить памятку?'),dict(role='user',content='Да.')]
    return dict(id=case,scenario='card',messages=messages)


async def smoke():
    for mode in run.paired.MODES:
        for product,accept,expected in [('',False,'omitted'),('Резерв',True,'accepted'),('Резерв',False,'declined'),('',True,'omitted'),(None,None,None)]:
            def server(request):
                b=json.loads(request.content)
                assert b['tools']==[run.TOOL] and b['tool_choice']=='auto' and b['messages'][0]['content']==run.RESOLVED.prompt
                draft=b.get('chat_template_kwargs',{}).get('enable_thinking') is True
                args=dict(reissue_confirmed=True,address='ПВ-327',upsell_offered=product or '',upsell_accepted=bool(accept))
                if draft or product is not None:
                    msg=dict(role='assistant',content=None,tool_calls=[dict(id='synth',type='function',function=dict(name='finish',arguments=json.dumps(args)))])
                    why='tool_calls'
                else: msg=dict(role='assistant',content='Хотите подключить услугу?');why='stop'
                return httpx.Response(200,json=dict(id='fixture-id',object='chat.completion',created=1,model='fixture',usage=dict(prompt_tokens=20,completion_tokens=4,total_tokens=24),
                         choices=[dict(index=0,finish_reason=why,message=msg,logprobs=None)]))
            row=await run.paired.one(fixture('card-fixture'),mode,'http://127.0.0.1/v1','fixture',100,httpx.MockTransport(server))
            assert row['status']=='ok',row.get('error')
            result=run.replay(row)
            if product is None: assert result['kind']=='text' and 'handler' not in result
            else:
                assert result['kind']=='finish' and result['arguments']['upsell_accepted'] is accept
                assert result['upsell_note']==expected and result['handler']['done'] and result['handler']['outcome']=='reissued'
    print('10 actual direct/bounded & handler paths checked; private-only calls ignored, declined/omitted differentiated.')


if __name__=='__main__': asyncio.run(smoke())
