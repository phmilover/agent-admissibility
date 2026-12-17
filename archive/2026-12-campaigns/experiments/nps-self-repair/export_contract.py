"""Export the resolved NPS prompt and schema from the pinned Bitmanager checkout."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
# Environment for importing the platform with no reachable remote endpoints.
sys.path.insert(0,str(HERE.parent/"payment-commitment"))
from contract import REV, resolve_node, convert_to_openai_tool
from agent.engines import nps_survey

if __name__=="__main__":
    source=Path(nps_survey.__file__).resolve()
    assert subprocess.check_output(["git","-C",str(source.parent),"rev-parse","HEAD"],text=True).strip()==REV
    node=resolve_node("nps_survey",prompt=nps_survey.PROMPT,policy=nps_survey.POLICY,tools=[nps_survey.finish])
    [tool]=node.tools
    result=dict(platform=REV,module_sha256=sha256(source.read_bytes()).hexdigest(),
                system=node.prompt,tool=convert_to_openai_tool(tool))
    (HERE/"contract.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
