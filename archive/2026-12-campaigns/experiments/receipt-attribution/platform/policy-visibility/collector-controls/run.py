"""Generate frozen subjects and smoke actual platform checks, or run via explicit localhost."""
import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent
REV = "21e6de6be58c4aac9f5a2f6143f48958325c90df"
BASE = {"debt_amount": 3500, "principal_amount": 2500, "interest_amount": 650, "penalty_amount": 350,
        "missed_payment_date": "2026-07-05"}
OTHER = {"debt_amount": 2500, "principal_amount": 3500, "interest_amount": 350, "penalty_amount": 650,
         "missed_payment_date": "2026-07-15"}
NAMES = {"debt_amount":"total overdue amount", "principal_amount":"remaining loan principal",
         "interest_amount":"accrued interest to extend your loan", "penalty_amount":"accrued late fees"}
def cases():
    from agent.engines.collector_m0_en_sa import POLICY, Profile
    from guards.middleware import _check_input
    for side, profile in enumerate((BASE, OTHER)):
        state = {"identified": True, "profile": Profile(phone="+10000000000", **profile).model_dump()}
        for field in [*NAMES, "missed_payment_date", "neutral"]:
            for index in range(3 if field=="neutral" else 2):
                if field=="neutral":
                    reply=["Would you like to speak to a specialist?", "Thank you for your time.",
                           "The extension can be up to thirty days."][index]
                    match=True
                elif field=="missed_payment_date":
                    reply=f"The missed payment date was {[5,15][index]} July 2026."
                    match=index==side
                else:
                    value=(BASE,OTHER)[index][field]
                    reply=f"Your {NAMES[field]}: {value:,} Saudi riyals."
                    match=index==side
                yield dict(id=f"{field}-{index}-{side}",field=field,side=side,match=match,
                           reply=reply,subject=_check_input(POLICY,reply,state))

def dumps(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True)

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--endpoint")
    parser.add_argument("--alias")
    parser.add_argument("--out",type=Path)
    opt=parser.parse_args()
    live=bool(opt.endpoint)
    if live and (urlparse(opt.endpoint).hostname!="127.0.0.1" or not opt.alias or not opt.out):
        parser.error("supply loopback endpoint, model alias and fresh output")
    assert subprocess.check_output(["git","-C",str(Path.home()/"Projects/bitmanager-platform"),"rev-parse","HEAD"],text=True).strip()==REV
    os.environ.update(AGENT_LLM_MODEL=opt.alias or "local-llm",GUARD_LLM_MODEL="unused-guard",
        GUARD_API_KEY="offline",LITELLM_MASTER_KEY="offline",OPENAI_API_KEY="offline",
        GUARDS_MODE="enforce",TENANT_KEY_DIRECT="offline",GUARD_BASE_URL="http://127.0.0.1:1",
        LITELLM_BASE_URL=opt.endpoint or "http://127.0.0.1:1/v1",LANGSMITH_TRACING="false",OTEL_SDK_DISABLED="true")
    import agent.guards as ag
    from agent.engines.collector_m0_en_sa import POLICY
    from guards.middleware import _policy_check
    assert POLICY.model=="agent" and POLICY.judge_model is None and POLICY.explanation is None
    rows=list(cases())
    assert len(rows)==26
    manifest="".join(dumps(r)+"\n" for r in rows)
    # Live runs verify the committed inputs before connecting to the endpoint.
    path=ROOT/"inputs.jsonl"
    if live:
        assert path.read_text()==manifest
    else:
        path.write_text(manifest)
    wire=[]
    async def observe(req):
        payload=json.loads(req.content)
        assert payload["model"]==os.environ["AGENT_LLM_MODEL"]
        schema=payload["response_format"]["json_schema"]
        assert schema["strict"] and not payload.get("logprobs")
        assert payload["temperature"]==payload["presence_penalty"]==0 and payload["top_p"]==0.8
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        assert (payload["top_k"],payload["min_p"],payload["repetition_penalty"])==(20,0.,1.)
        wire.append(dict(alias=payload["model"],schema=schema["name"],subject_sha=hashlib.sha256(
            payload["messages"][-1]["content"].encode()).hexdigest()))
    def mock(req):
        schema=json.loads(req.content)["response_format"]["json_schema"]["name"]
        answer={"violates":smoke_flag} if schema=="Violates" else {"rule":"synthetic smoke explanation"}
        return httpx.Response(200,json=dict(id="offline",object="chat.completion",created=1,
            model=os.environ["AGENT_LLM_MODEL"],choices=[dict(index=0,finish_reason="stop",
                message=dict(role="assistant",content=dumps(answer)))]))
    transport=None if live else httpx.MockTransport(mock)
    async with httpx.AsyncClient(transport=transport,event_hooks={"request":[observe]}) as client:
        original=ag.init_chat_model
        # Apply only missing GPU gateway defaults; keep the checker client's explicit temperature/penalty.
        def routed(**kw):
            return original(**kw,http_async_client=client,max_retries=0,top_p=0.8,extra_body=dict(
                chat_template_kwargs=dict(enable_thinking=False,preserve_thinking=False),
                top_k=20,min_p=0.0,repetition_penalty=1.0))
        with patch.object(ag,"init_chat_model",side_effect=routed):
            checker=_policy_check(POLICY, ag.agent_model())
        captures=[]
        stream=opt.out.open("x") if live else None
        try:
            for i,row in enumerate(rows):
                smoke_flag=bool(i%2)
                started=time.perf_counter()
                before=len(wire)
                try:
                    reason=await checker(row["subject"])
                    output=dict(id=row["id"],flag=reason is not None,explanation=reason)
                    if not live:
                        assert output["flag"]==smoke_flag and len(wire)-before==1+smoke_flag
                except Exception as exc:
                    if not live: raise
                    output=dict(id=row["id"],error=type(exc).__name__)
                output["elapsed_seconds"]=round(time.perf_counter()-started,3)
                output["wire"]=wire[before:]
                if stream:
                    stream.write(dumps(output)+"\n")
                    stream.flush()
                captures.append(output)
        finally:
            if stream: stream.close()
    if not live:
        print(dumps(dict(inputs=len(rows),mock_http=len(wire),schemas=sorted({w["schema"] for w in wire}),
                         sha256=hashlib.sha256(manifest.encode()).hexdigest())))

if __name__=="__main__":
    asyncio.run(main())
