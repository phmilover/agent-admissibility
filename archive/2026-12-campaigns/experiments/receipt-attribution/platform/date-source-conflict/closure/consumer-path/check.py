"""Call the real finish and pinned API row serializers with synthetic data, without opening any sockets."""
import ast
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

ROOT=Path.home()/"Projects/bitmanager-platform"
HERE=Path(__file__).resolve().parent
def no_network(event,args):
    if event in ("socket.connect","socket.getaddrinfo"):raise RuntimeError("offline only")
sys.addaudithook(no_network)
def function(relative,name,context):
    p=ROOT/relative
    node=next(n for n in ast.parse(p.read_bytes()).body if getattr(n,"name",None)==name)
    node.decorator_list=[]
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),"exec",flags=__import__("__future__").annotations.compiler_flag),context)
    return context[name]
def main():
    assert subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()=="21e6de6be58c4aac9f5a2f6143f48958325c90df"
    os.environ.update(TENANT_KEY_DIRECT="offline",GUARD_LLM_MODEL="offline",AGENT_LLM_MODEL="offline",GUARD_API_KEY="offline",
        LITELLM_MASTER_KEY="offline",OPENAI_API_KEY="offline",GUARDS_MODE="enforce",GUARD_BASE_URL="http://127.0.0.1:1",
        LITELLM_BASE_URL="http://127.0.0.1:1/v1",LANGSMITH_TRACING="false",OTEL_SDK_DISABLED="true")
    from agent.engines import informer
    schema=informer.graph.get_output_jsonschema()
    assert set(schema["properties"])=={"done","outcome","result"}
    rows=[]
    for i,step in enumerate(["Ожидание платежа 8 марта","Ожидание платежа 10 марта"],1):
        call=dict(type="tool_call",id=f"test-{i}",name="finish",args=dict(delivered=True,reaction="Запрошен срок",next_step=step))
        state=informer.finish.invoke(call).update
        crm={"client":{"next_payment_date":"2027-03-08"}}
        env=dict(output_schema=AsyncMock(return_value=schema),_values=AsyncMock(return_value={**crm,**state}))
        output=asyncio.run(function("transport/src/agent_client.py","call_outcome",env)("test","informer"))
        assert set(output)=={"done","outcome","result"} and step in output["result"]
        rows.append(dict(session_id=f"case-{i}",output=output,member_input=crm))
    public=subprocess.run([sys.executable,__file__,"api"],input=json.dumps(rows),
                          stdout=subprocess.PIPE,text=True,check=True)
    (HERE/"sample.json").write_text(json.dumps(json.loads(public.stdout),ensure_ascii=False,indent=2)+"\n")
def api():
    sys.path.insert(0,str(ROOT/"campaigns/src"))
    from workflows.outcomes import agent_output,public_output,reached,OUTCOME_UNIVERSAL,CRM_RECORD,CAMPAIGN_FAILURE
    from workflows.retry_policy import should_redial
    env=dict(agent_output=agent_output,public_output=public_output,reached=reached,OUTCOME_UNIVERSAL=OUTCOME_UNIVERSAL,
             CRM_RECORD=CRM_RECORD,CAMPAIGN_FAILURE=CAMPAIGN_FAILURE)
    row_fn=function("campaigns/worker/activities.py","_outcome_row",env)
    attempt=function("bff/routes/flows.py","_attempt",env)
    result=[]
    for v in json.load(sys.stdin):
        row=row_fn(SimpleNamespace(**v,org="synthetic",run_id="run",job_id="job",member_id="member",
                                  agent="informer",mode="simulate",closed_at="2027-03-01T10:00:00Z",record_id=42,failure_type=None))
        response=attempt(row,{})
        assert response["output"]==v["output"] and response["input"]==v["member_input"] and response["record_id"]==42
        result.append(dict(api=response,redial=should_redial(v["output"],[],[])))
    assert result[0]["redial"]==result[1]["redial"]
    print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":api() if sys.argv[1:]==["api"] else main()
