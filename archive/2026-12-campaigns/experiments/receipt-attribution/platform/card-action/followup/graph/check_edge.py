"""Offline behavior of the real SDK adapter for valid, empty, missing and malformed reasoning."""
import asyncio,json
from unittest.mock import patch
import httpx
import bounded
async def check():
    case=json.loads((bounded.HERE.parent/'blind.jsonl').read_text().splitlines()[0])
    rows={}
    original=bounded.fake
    for name in ('empty_with_public','missing_all','wrong_shape','public_reasoning','truncated_final'):
        def variant(req):
            first=json.loads(req.content)['chat_template_kwargs']['enable_thinking']
            data=original(req).json();choice=data['choices'][0];message=choice['message']
            if first and name=='empty_with_public':
                message.update(reasoning_content=None,content='Промежуточный текст.')
            if first and name=='missing_all':message.update(reasoning_content=None,content=None)
            if first and name=='wrong_shape':message['reasoning_content']=['bad']
            if not first and name=='public_reasoning':message['reasoning_content']='should-be-rejected'
            if not first and name=='truncated_final':choice['finish_reason']='length'
            return httpx.Response(200,json=data)
        with patch.object(bounded,'fake',variant):
            try:
                result=await bounded.use(case,True);assert name=='empty_with_public' and result['text']=='Благодарю за обращение.'
                rows[name]='public_only'
            except Exception as e:
                if name=='empty_with_public':raise
                rows[name]=type(e).__name__
    print(rows)
    (bounded.HERE/'edge-cases.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':asyncio.run(check())
