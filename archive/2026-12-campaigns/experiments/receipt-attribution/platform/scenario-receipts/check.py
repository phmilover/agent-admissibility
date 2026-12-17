"""Record real per-engine graph continuations with a deterministic in-process mock model."""
import ast
import asyncio
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

P=Path.home()/"Projects/bitmanager-platform"
H=Path(__file__).resolve().parent
os.environ.update(TENANT_KEY_DIRECT="offline",GUARD_LLM_MODEL="offline",AGENT_LLM_MODEL="offline",
    GUARD_API_KEY="offline",LITELLM_MASTER_KEY="offline",OPENAI_API_KEY="offline",GUARDS_MODE="enforce",
    GUARD_BASE_URL="http://127.0.0.1:1",LITELLM_BASE_URL="http://127.0.0.1:1/v1",LANGSMITH_TRACING="false",OTEL_SDK_DISABLED="true")
def nonetwork(event,args):
    if event in ("socket.connect","socket.getaddrinfo"):raise RuntimeError("offline only")
sys.addaudithook(nonetwork)
import httpx
from agent.bounded_chat import BoundedThinkingChatOpenAI
from langchain_openai import ChatOpenAI

# A and B for each field. 'Filled' changes one field from A to B with other fields A.
VALUES={
"card_reissue":dict(reissue_confirmed=(True,False),address=("пункт Альфа","пункт Бета"),upsell_offered=("Пакет",""),upsell_accepted=(True,False)),
"collector_hard":dict(restructure_agreed=(True,False),option=("вариант А","вариант Б"),reason=("причина А","причина Б"),escalate=(False,True)),
"collector_soft":dict(ptp_date=("10 июля","11 июля"),ptp_amount=("100","200"),reason=("причина А","причина Б"),escalate=(False,True)),
"informer":dict(delivered=(True,False),reaction=("пересказал","переспросил"),next_step=("перезвонить","направить письмо")),
"kyc_verify":dict(verified=(True,False),id_method=("видео","отделение"),scheduled_time=("10:00","16:00")),
"lead_qualify":dict(product=("А","Б"),income=("100","200"),purpose=("ремонт","покупка"),amount=("300","400"),term=("год","два года"),qualified=(True,False),next_step=("уточнить","перезвонить")),
"nps_survey":dict(score=(7,8),driver=("удобство","срок"),comment=("ответили","уточнили")),
"reminder_predue":dict(will_pay=(True,False),reschedule_request=("на неделю","на месяц")),
"support_inbound":dict(topic=("статус","адрес"),resolved=(True,False),escalate=(False,True)),
"upsell_invest":dict(product_interest=("А","Б"),consult_booked=(True,False),when=("10:00","16:00"))}

CONDITIONAL=[("card_reissue",{"upsell_offered":""},"upsell_accepted"),("collector_hard",{"restructure_agreed":False},"option"),
             ("collector_soft",{"ptp_date":""},"ptp_amount"),("collector_hard",{"restructure_agreed":False},"escalate"),
             ("nps_survey",{"score":None},"comment")]


async def execute(engine,args):
    module=importlib.import_module("agent.engines."+engine)
    tc="synthetic-finish";requests=[];finals=[];result={}
    def respond(http):
        req=json.loads(http.content);guard=req["model"]=="offline-guard"
        if guard:msg=dict(role="assistant",content="Нет")
        elif req.get("chat_template_kwargs",{}).get("enable_thinking"):
            requests.append(req);msg=dict(role="assistant",content=None,reasoning_content="draft")
        else:
            finals.append(req)
            if len(finals)==1:
                msg=dict(role="assistant",content=None,tool_calls=[dict(id=tc,type="function",
                    function=dict(name="finish",arguments=json.dumps(args,ensure_ascii=False)))])
            else:msg=dict(role="assistant",content="Спасибо. До свидания.")
        choice=dict(index=0,message=msg,finish_reason="tool_calls" if "tool_calls" in msg else "stop")
        if guard:choice["logprobs"]=dict(content=[dict(token="Нет",logprob=0.0,top_logprobs=[dict(token="Нет",logprob=0.0)])])
        return httpx.Response(200,json=dict(id="offline",created=1,object="chat.completion",model=req["model"],
                                  choices=[choice],usage=dict(completion_tokens=1,prompt_tokens=1,total_tokens=2)))
    transport=httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport) as ac:
        with httpx.Client(transport=transport) as c:
            def model(name):return ChatOpenAI(model=name,base_url="http://offline.invalid/v1",api_key="offline",http_client=c,http_async_client=ac,streaming=False)
            def actor(**kw):return BoundedThinkingChatOpenAI(**kw,http_client=c,http_async_client=ac)
            with patch("agent._tenant_model.BoundedThinkingChatOpenAI",side_effect=actor),patch("agent.guards.guard_model",return_value=model("offline-guard")):
                graph=module.build(model=model("offline-dialog"),checkpointer=False)
                async for _,mode,event in graph.astream(dict(client={},messages=[dict(role="user",content="Спасибо, до свидания.")]),
                        config={"recursion_limit":18,"configurable":{"org":"offline-research"}},stream_mode=["updates"],subgraphs=True):
                    if mode=="updates" and engine in event:
                        result={k:v for k,v in event[engine].items() if k in ["done","outcome","result","score"]}
    assert len(requests)==len(finals)==2,(engine,len(requests),len(finals))
    hist=requests[1]["messages"];action,receipt=hist[-2:]
    assert receipt["role"]=="tool" and receipt["tool_call_id"]==action["tool_calls"][0]["id"]==tc
    assert json.loads(action["tool_calls"][0]["function"]["arguments"])==args and result["done"]
    cleaned=hist[:-1]+[{**receipt,"content":"Итог принят."}]
    assert json.loads(cleaned[-2]["tool_calls"][0]["function"]["arguments"])==args
    return dict(args=args,tool=receipt["content"],state=result)


async def main():
    assert subprocess.check_output(["git","-C",str(P),"rev-parse","HEAD"],text=True).strip()=="21e6de6be58c4aac9f5a2f6143f48958325c90df"
    direct=[]
    for f in (P/"agent/src/agent/engines").glob("*.py"):
        for node in ast.parse(f.read_bytes()).body:
            if isinstance(node,ast.FunctionDef) and node.name=="finish" and any(isinstance(n,ast.Call)
                and isinstance(n.func,ast.Name) and n.func.id=="finish_command" for n in ast.walk(node)):
                direct.append(f.stem)
    assert set(direct)==set(VALUES)
    cache={};pairs=[]
    for engine,values in VALUES.items():
        base={k:v[0] for k,v in values.items()}
        cases=[("filled",{},k) for k in base]+[("conditional",over,k) for e,over,k in CONDITIONAL if e==engine]
        if engine=="nps_survey":cases.append(("no_score",{},"score"))
        for setting,over,field in cases:
            a=base|over;b=a|{field:None if setting=="no_score" else values[field][1]}
            assert a!=b
            ids=[]
            for args in [a,b]:
                uid=engine+":"+json.dumps(args,sort_keys=True,ensure_ascii=False)
                if uid not in cache:cache[uid]=await execute(engine,args)
                ids.append(uid)
            x,y=[cache[i] for i in ids]
            pairs.append(dict(engine=engine,setting=setting,field=field,first=x,second=y,
                              same_tool=x["tool"]==y["tool"],same_state=x["state"]==y["state"]))
    (H/"pairs.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in pairs))
    print(len(cache),len(pairs),[(r["engine"],r["setting"],r["field"]) for r in pairs if r["same_tool"]])
if __name__=="__main__":asyncio.run(main())
