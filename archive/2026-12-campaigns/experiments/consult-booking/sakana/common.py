"""Small coordinator-side helpers. Candidate programs receive public messages only."""
import hashlib
import json
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
ARC=Path.home()/"bm-work/sites/admissibility-consult-booking-20261203/sakana"
FIX=HERE.parent/"fixtures"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return [json.loads(l) for l in p.open()]
def run(program,data):
    request="".join(json.dumps({"messages":r["messages"]})+"\n" for r in data)
    proc=subprocess.run(["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL",
          "--security-opt=no-new-privileges","--memory=256m","--pids-limit=32","-i","--mount",
          f"type=bind,src={program.resolve()},dst=/candidate.py,readonly","--entrypoint","python3",
          "agentic-scientist/interp-investigate:f8ae47d","/candidate.py"],
          input=request,timeout=60,check=True,text=True,capture_output=True)
    preds=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(preds)==len(data)
    return preds
