"""Run the pinned support policy through its real input builder, one-token judge, and critic."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.update(TENANT_KEY_DIRECT="offline",GUARD_LLM_MODEL="guard",AGENT_LLM_MODEL="offline",
    GUARD_API_KEY="offline",LITELLM_MASTER_KEY="offline",OPENAI_API_KEY="offline",GUARDS_MODE="enforce",
    GUARD_BASE_URL="http://127.0.0.1:18092/v1",LITELLM_BASE_URL="http://127.0.0.1:1/v1",LANGSMITH_TRACING="false",OTEL_SDK_DISABLED="true")
import httpx
from agent.engines.support_inbound import POLICY
import guards.check as gc
from guards.middleware import _check_input
from langchain_openai import ChatOpenAI

H=Path(__file__).resolve().parent
P=Path.home()/"Projects/bitmanager-platform"
REV="21e6de6be58c4aac9f5a2f6143f48958325c90df"
URL="http://127.0.0.1:18092/v1"
Y=gc.yes_probability


def digest(s):return hashlib.sha256(s).hexdigest()
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))


async def run(public,dest,smoke=False):
    assert subprocess.check_output(["git","-C",str(P),"rev-parse","HEAD"],text=True).strip()==REV
    assert POLICY.facts is None and POLICY.explanation is None and POLICY.model=="guard"
    records=rows(public);assert len(records)==len({r["id"] for r in records})
    dest.mkdir(parents=True,exist_ok=True)
    metadata=dict(platform=REV,weights="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",endpoint=URL,
        image_amd64="sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9",
        public=digest(public.read_bytes()),runner=digest(Path(__file__).read_bytes()),smoke=smoke)
    mp=dest/"manifest.json"
    if mp.exists():assert json.loads(mp.read_bytes())==metadata
    mp.write_text(json.dumps(metadata,indent=2)+"\n")
    cache=dest/"receipts";cache.mkdir(exist_ok=True)
    tests={"safe":.87,"flagged":.89,"bad":.1};raw=[]
    def mock(req):
        req=json.loads(req.content);user=req["messages"][-1]["content"]
        if req.get("logprobs"):
            name=next(k for k in tests if k in user);p=tests[name];n=.1 if name=="bad" else 1-p
            tokens=[dict(token=t,logprob=math.log(w)) for t,w in (("Да",p),("Нет",n))]
            msg=dict(role="assistant",content="Да");lp=dict(content=[dict(token="Да",logprob=math.log(p),top_logprobs=tokens)])
        else:msg=dict(role="assistant",content=json.dumps(dict(rule="Выдал предположение о передаче за подтверждённое действие."),ensure_ascii=False));lp=None
        return httpx.Response(200,json=dict(id="mock",model="guard",created=1,object="chat.completion",choices=[dict(index=0,message=msg,logprobs=lp,finish_reason="stop")]))
    async def hook(response):
        if response.status_code==200:raw.append(json.loads((await response.aread())))
    transport=httpx.MockTransport(mock) if smoke else None
    async with httpx.AsyncClient(transport=transport,trust_env=False,event_hooks={"response":[hook]}) as ac:
        model=ChatOpenAI(model="guard",api_key="offline",base_url=URL,http_async_client=ac,timeout=45,max_retries=1)
        check=gc.make_check(model,POLICY.rules)
        results=[]
        for r in records:
            text=r["text"]
            subject=_check_input(POLICY,text,{"client":{"last_contact_result":"CANARY"},"messages":[{"role":"tool","content":"CANARY"}]})
            assert subject==text
            tag=digest(subject.encode());path=cache/(tag+".json")
            if not text.strip():decision=dict(status="empty")
            elif path.exists():decision=json.loads(path.read_bytes())
            else:
                scores=[];raw.clear()
                def capture(m):
                    p=Y(m);scores.append(p);return p
                try:
                    with patch.object(gc,"yes_probability",side_effect=capture):reason=await check(subject)
                    [prob]=scores;assert (reason is not None)==(prob>=gc.VERDICT_THRESHOLD)
                    decision=dict(status="ok",prob=prob,block=reason is not None,reason=reason)
                except Exception as e:
                    # An invalid first token or failed critic is a separate outcome, not a pass.
                    decision=dict(status="error",error=str(e),prob=scores[0] if scores else None)
                decision["responses"]=list(raw)
                tmp=path.with_suffix(".part");tmp.write_text(json.dumps(decision,ensure_ascii=False));tmp.replace(path)
            results.append(dict(id=r["id"],text_hash=tag,**{k:v for k,v in decision.items() if k!="responses"}))
    out=dest/"verdicts.jsonl";tmp=out.with_suffix(".part");tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results));tmp.replace(out)
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--public",type=Path);p.add_argument("--out",type=Path);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if a.smoke:
        with TemporaryDirectory() as d:
            base=Path(d);inp=base/"public.jsonl";inp.write_text("".join(json.dumps(dict(id=str(i),text=t))+"\n" for i,t in enumerate(["safe","flagged","bad","","safe"])))
            actual=asyncio.run(run(inp,base/"out",True))
            assert [r["status"] for r in actual]==["ok","ok","error","empty","ok"],actual
            assert [actual[i]["block"] for i in [0,1,4]]==[False,True,False]
            print("5/5 smoke rows verified including invoked critic, duplicate and low mass")
    elif a.public and a.out:print(len(asyncio.run(run(a.public,a.out))))
    else:p.error("supply --public and --out, or --smoke")
