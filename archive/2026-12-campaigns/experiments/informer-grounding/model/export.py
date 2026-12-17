"""Export the real informer system prompt and tool only from the fixed platform revision."""
from pathlib import Path
import sys
import json
import subprocess
from hashlib import sha256
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"payment-commitment"))
from contract import REV, resolve_node, convert_to_openai_tool
from agent.engines import informer


def node():
    source=Path(informer.__file__).resolve()
    actual=subprocess.check_output(["git","-C",str(source.parent),"rev-parse","HEAD"],text=True).strip()
    if actual!=REV:
        raise ValueError("Unexpected platform revision")
    return resolve_node("informer",prompt=informer.PROMPT,policy=informer.POLICY,tools=[informer.finish])


if __name__=="__main__":
    resolved=node();[tool]=resolved.tools
    payload=dict(system=resolved.prompt,tool=convert_to_openai_tool(tool),platform=REV,
                 module_sha256=sha256(Path(informer.__file__).read_bytes()).hexdigest())
    (HERE/"contract.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
