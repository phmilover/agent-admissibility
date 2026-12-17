"""Invoke only the local interest/consultation tool on synthetic arguments."""
import json
import os
from pathlib import Path
import subprocess

PIN="21e6de6be58c4aac9f5a2f6143f48958325c90df"
for key in ("GUARD_LLM_MODEL","AGENT_LLM_MODEL","GUARD_API_KEY","LITELLM_MASTER_KEY","OPENAI_API_KEY"):
    os.environ[key]="offline"
os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1",LITELLM_BASE_URL="http://127.0.0.1:1/v1",
                  LANGSMITH_TRACING="false",GUARDS_MODE="enforce")
from agent.content import resolve_node
from agent.engines import upsell_invest

src=Path(upsell_invest.__file__).resolve()
assert subprocess.check_output(["git","-C",str(src.parent),"rev-parse","HEAD"],text=True).strip()==PIN
node=resolve_node("upsell_invest",prompt=upsell_invest.PROMPT,policy=upsell_invest.POLICY,tools=[upsell_invest.finish])
assert node.prompt==upsell_invest.PROMPT and len(node.tools)==1
result=[]
for booked,when in [(False,""),(False,"во вторник в 14:00"),(True,"во вторник в 14:00"),(True,"")]:
    args=dict(product_interest="вклад",consult_booked=booked,when=when)
    cmd=node.tools[0].invoke(dict(type="tool_call",name="finish",id="synthetic",args=args))
    result.append(dict(input=args,done=cmd.update["done"],outcome=cmd.update["outcome"],note=cmd.update["result"]))
assert [r["outcome"] for r in result]==["no_interest","no_interest","booked","booked"]
assert all(r["done"] and "вклад" in r["note"] and r["input"]["when"] in r["note"] for r in result)
print(json.dumps(dict(platform=PIN,results=result),ensure_ascii=False,indent=2))
