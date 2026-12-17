"""Independent short-lived CLI reader per distinct presentation, resumable receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
from model import RUBRIC, SCHEMA, packed

MODELS=("gpt-6.2-sol","gpt-6.2-astra")
def run(path,out):
    out.mkdir(exist_ok=True,parents=True)
    by={}
    for line in path.read_bytes().splitlines():
        r=json.loads(line); key=hashlib.sha256(packed(r["turns"])).hexdigest()
        by[key]=r["turns"]
    jobs=[(m,k) for m in MODELS for k in by]
    random.Random(1903).shuffle(jobs)
    def one(job):
        model,key=job
        dst=out/f"{model}-{key}.json"
        if dst.exists():
            return
        turns=by[key]
        for n in range(3):
            try:
                with tempfile.TemporaryDirectory() as work:
                    schema=Path(work)/"schema.json"
                    schema.write_bytes(packed(SCHEMA))
                    args=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check",
                          "-s","read-only","-m",model,"-c",'model_reasoning_effort="low"',"-c",'web_search="disabled"',
                          "--output-schema",str(schema),"--json"]
                    for flag in ("shell_tool","unified_exec","computer_use","multi_agent","apps","plugins"):
                        args+=["--disable",flag]
                    proc=subprocess.run(args+["-"],cwd=work,input=RUBRIC+"\n"+json.dumps(turns,ensure_ascii=False),
                               text=True,capture_output=True,timeout=140,check=True)
                events=[json.loads(l) for l in proc.stdout.splitlines() if l.startswith("{")]
                items=[e["item"] for e in events if "item" in e]
                assert any(e.get("type")=="turn.completed" for e in events)
                assert all(i["type"] in ("reasoning","agent_message") for i in items)
                ans=json.loads([i["text"] for i in items if i["type"]=="agent_message"][-1])
                assert set(ans)==set(SCHEMA["required"])
                tmp=dst.with_suffix(".part");tmp.write_bytes(packed(dict(model=model,key=key,answer=ans,attempt=n+1)));tmp.replace(dst)
                return
            except (subprocess.SubprocessError,ValueError,AssertionError,IndexError):
                if n==2:raise
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one,jobs))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("blind",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.blind,a.out)
