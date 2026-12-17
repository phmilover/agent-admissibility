"""Export the real effective tools, graph output schemas and synthetic field combinations."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
REV="21e6de6be58c4aac9f5a2f6143f48958325c90df"
for name in ("GUARD_LLM_MODEL","AGENT_LLM_MODEL","GUARD_API_KEY","LITELLM_MASTER_KEY","OPENAI_API_KEY"):
    os.environ[name]="offline"
os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1",GUARDS_MODE="enforce",LITELLM_BASE_URL="http://127.0.0.1:1/v1",LANGSMITH_TRACING="false")
from agent.content import resolve_node
from agent.engines import informer,support_inbound

def main():
    outputs=[]
    for module in (support_inbound,informer):
        name=module.__name__.split(".")[-1]
        assert subprocess.check_output(["git","-C",str(Path(module.__file__).parent),"rev-parse","HEAD"],text=True).strip()==REV
        resolved=resolve_node(name,prompt=module.PROMPT,policy=module.POLICY,tools=[module.finish])
        [tool]=resolved.tools
        schema=module.graph.get_output_jsonschema()
        grid=([dict(topic="проверка статуса",resolved=r,escalate=e) for r,e in itertools.product((False,True),repeat=2)]
              if name=="support_inbound" else [dict(delivered=b,reaction="просит специалиста",next_step="передам оператору") for b in (False,True)])
        for args in grid:
            update=tool.invoke(dict(type="tool_call",name=tool.name,id="local",args=args)).update
            outcomes={k:v for k,v in update.items() if k!="messages"}
            outputs.append(dict(agent=name,tool=tool.name,args=args,result=outcomes,model_tool_message=update["messages"][0].content,schema=schema))
    (HERE/"agent.json").write_text(json.dumps(outputs,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":main()
