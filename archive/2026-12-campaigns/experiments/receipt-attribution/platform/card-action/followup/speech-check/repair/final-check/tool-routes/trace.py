"""Inject real first/retry outputs and controlled decisions at the model transport boundary."""
import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"graph"))
import capture
from agent.engines import support_inbound
from agent.bounded_chat import BoundedThinkingChatOpenAI
from langchain_openai import ChatOpenAI

ARC=Path.home()/"bm-work/sites/admissibility-guard-repair-20261203/final-check"
MARKER="Тестовое продолжение графа."
def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]

async def trace(row,second_block, *, engine=support_inbound, state=None,
                critic_rule="Сверьте статус карты перед ответом клиенту."):
    if state is None:
        state=dict(client={}, messages=[dict(role="user",content="Уточните статус карты.")])
    engine_name=engine.__name__.rsplit(".",1)[-1]
    replies=[dict(role="assistant",content=row["first_text"]),
             dict(role="assistant",content=row["text"],tool_calls=row["calls"]),
             dict(role="assistant",content=MARKER)]
    checked=[]; requests=[]; frames=[]; outcome=None
    def respond(http):
        req=json.loads(http.content);guard=req["model"]=="offline-guard"; verdict=False
        if guard and req.get("response_format"):
            msg=dict(role="assistant",content=json.dumps({"rule":critic_rule},ensure_ascii=False))
        elif guard:
            verdict=True
            checked.append(req["messages"][-1]["content"])
            blocked=len(checked)==1 or (len(checked)==2 and second_block)
            word="Да" if blocked else "Нет"
            msg=dict(role="assistant",content=word)
        elif req.get("chat_template_kwargs",{}).get("enable_thinking"):
            requests.append(req)
            msg=dict(role="assistant",content=None,reasoning_content="offline")
        else:
            assert 1<=len(requests)<=3
            msg=replies[len(requests)-1]
        choice=dict(index=0,message=msg,finish_reason="tool_calls" if msg.get("tool_calls") else "stop")
        if verdict:
            choice["logprobs"]=dict(content=[dict(token=word,logprob=0.,top_logprobs=[dict(token=word,logprob=0.)])])
        return httpx.Response(200,json=dict(id="offline",object="chat.completion",created=1,model=req["model"],choices=[choice],usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2)))
    transport=httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport)as a:
        with httpx.Client(transport=transport)as c:
            def model(name):return ChatOpenAI(model=name,base_url="http://offline.invalid/v1",api_key="offline",http_client=c,http_async_client=a,streaming=False)
            def actor(**kw):return BoundedThinkingChatOpenAI(**kw,http_client=c,http_async_client=a)
            with patch("agent._tenant_model.BoundedThinkingChatOpenAI",side_effect=actor),patch("agent.guards.guard_model",return_value=model("offline-guard")):
                graph=engine.build(model=model("offline-dialog"),checkpointer=False)
                async for _,mode,event in graph.astream(state,
                    config={"configurable":{"org":"offline-research"}},stream_mode=["custom","updates"],subgraphs=True):
                    if mode=="custom": frames.append(event)
                    elif engine_name in event:
                        outcome={k:v for k,v in event[engine_name].items() if k in ("outcome","result","done")}
    mixed=bool(row["text"].strip())
    assert len(requests)==3 and len(checked)==2+int(mixed)
    action,receipt=requests[-1]["messages"][-2:]
    assert action["role"]=="assistant" and receipt["role"]=="tool"
    assert receipt["tool_call_id"]==action["tool_calls"][0]["id"]==row["calls"][0]["id"]
    assert json.loads(action["tool_calls"][0]["function"]["arguments"])==json.loads(row["calls"][0]["function"]["arguments"])
    assert "Поблагодари и попрощайся" in receipt["content"] and outcome["done"]
    events=[f for f in frames if f.get("type")=="assistant_text"]
    assert events[-1]["text"]==MARKER
    assert len(events)==1+mixed
    real=events[:-1]
    if mixed:
        expected=engine.POLICY.canned if second_block else row["text"]
        assert real[0]["text"]==expected and bool(real[0]["guard"]["replaced"])==bool(second_block)
        assert row["text"] in checked[1]
    return dict(id=row["id"],second_block=second_block,published_before_receipt=[f["text"] for f in real],
                finish_registered=outcome,matched_tool_id=receipt["tool_call_id"],followup_actor_called=True,
                next_speech_is_injected=True,judged_retry=mixed)

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--observed",type=Path)
    opt=parser.parse_args()
    sys.addaudithook(capture.no_network)
    cases=[r for r in read(ARC/"cases.jsonl") if r["path"]=="tool_route"]
    checks={} if not opt.observed else {r["id"]:r for r in read(opt.observed)}
    subjects={r["id"]:r["text"] for r in read(ARC/"tool-routes/inputs.jsonl")}
    assert len(cases)==33
    if opt.observed: assert set(checks)==set(subjects)
    with opt.out.open("x") as sink:
        for r in cases:
            if not r["text"].strip(): flags=[None]
            elif opt.observed:
                v=checks[r["id"]]
                assert hashlib.sha256(subjects[r["id"]].encode()).hexdigest()==v["text_hash"]
                if v["status"]!="ok": continue
                flags=[v["block"]]
            else: flags=[False,True]
            for flag in flags:
                record=await trace(r,flag)
                sink.write(json.dumps(record,ensure_ascii=False)+"\n")
    print("verified",len(read(opt.out)))

if __name__=="__main__":
    asyncio.run(main())
