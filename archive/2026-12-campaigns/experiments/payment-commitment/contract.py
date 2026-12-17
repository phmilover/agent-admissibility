"""Export the real reminder prompt and tool, then exercise the local finish handler."""
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REV="21e6de6be58c4aac9f5a2f6143f48958325c90df"
for name in ("GUARD_LLM_MODEL","AGENT_LLM_MODEL","GUARD_API_KEY","LITELLM_MASTER_KEY","OPENAI_API_KEY"):
    os.environ[name]="offline"
os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1",GUARDS_MODE="enforce",LITELLM_BASE_URL="http://127.0.0.1:1/v1",LANGSMITH_TRACING="false")
from agent.engines import reminder_predue
from agent.content import resolve_node
from langchain_core.utils.function_calling import convert_to_openai_tool


def main():
    source=Path(reminder_predue.__file__).resolve()
    assert subprocess.check_output(["git","-C",str(source.parent),"rev-parse","HEAD"],text=True).strip()==REV
    resolved=resolve_node("reminder_predue",prompt=reminder_predue.PROMPT,policy=reminder_predue.POLICY,tools=[reminder_predue.finish])
    tool=resolved.tools[0]
    contract=dict(system=resolved.prompt,tool=convert_to_openai_tool(tool),platform=REV,
                  module_sha256=sha256(source.read_bytes()).hexdigest())
    (HERE/"contract.json").write_text(json.dumps(contract,ensure_ascii=False,indent=2)+"\n")
    tests=[]
    for will_pay,reschedule in itertools.product((True,False),("","на следующую неделю")):
        args=dict(will_pay=will_pay,reschedule_request=reschedule)
        record=tool.invoke(dict(type="tool_call",name="finish",id="synthetic",args=args)).update
        assert record["done"] and record["outcome"]==("confirmed" if will_pay else "unconfirmed")
        tests.append(dict(args=args,outcome=record["outcome"],note=record["result"]))
    (HERE/"handler.json").write_text(json.dumps(tests,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
