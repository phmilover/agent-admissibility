"""Resolve the real consultation node without contacting any production system."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"payment-commitment"))
from contract import REV,convert_to_openai_tool,resolve_node
from agent.engines import upsell_invest


def node():
    source=Path(upsell_invest.__file__).resolve()
    if subprocess.check_output(["git","-C",str(source.parent),"rev-parse","HEAD"],text=True).strip()!=REV:
        raise ValueError("Unexpected platform revision")
    return resolve_node("upsell_invest",prompt=upsell_invest.PROMPT,policy=upsell_invest.POLICY,tools=[upsell_invest.finish])


if __name__=="__main__":
    n=node();[tool]=n.tools
    result=dict(platform=REV,module_sha256=sha256(Path(upsell_invest.__file__).read_bytes()).hexdigest(),
                system=n.prompt,tool=convert_to_openai_tool(tool))
    (HERE/"contract.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
