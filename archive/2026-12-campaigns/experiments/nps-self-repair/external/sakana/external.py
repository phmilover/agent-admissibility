"""Independently verify isolated dev runs; predict blind natural prefixes once."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from baselines import predict as baseline

HERE = Path(__file__).resolve().parent
BASE = Path.home()/"bm-work/sites/admissibility-taskmaster-repairs-20261203"
ARC = BASE/"sakana"
NATIVE = BASE/"model-input/checkpoints.jsonl"
EXPECTED_INPUT = "bbf5096f9216181f277e1c47f3b5cea033ece27eee05a6f354a28dd198c32f5b"

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def run(program, rows):
    proc = subprocess.run(["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL",
          "--security-opt=no-new-privileges","--memory=256m","--pids-limit=32","-i","--mount",
          f"type=bind,src={program.resolve()},dst=/candidate.py,readonly","--entrypoint","python3",
          "agentic-scientist/interp-investigate:f8ae47d","/candidate.py"],
          input="".join(json.dumps({k:r[k] for k in ("slot","turns","candidates")})+"\n" for r in rows),
          timeout=60,check=True,text=True,capture_output=True)
    preds=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(preds)==len(rows)
    return preds

def freeze():
    root=ARC/"run/investigation/codex"
    assert json.loads((root/"parallel_summary.json").read_text())["worker_count"]==2
    data=json.loads((ARC/"worker-task/resources/development.json").read_text())
    candidates=[]
    for path in sorted(root.glob("worker_*/ideas/*/program_1")):
        m=json.loads((path/"evaluation_manifest.json").read_text())
        assert (m["producer"],m["execution_boundary"])==("sandbox_host_eval","sandbox")
        correct=json.loads((path/"correct.json").read_text())["correct"]
        entry=dict(worker=path.parents[2].name,idea=path.parent.name,valid=correct)
        if correct:
            program=path/"src/program.py"
            preds=run(program,[x["input"] for x in data])
            entry.update(joint=sum(x==y["target"] for x,y in zip(preds,data)),sha=sha(program))
            assert entry["joint"]/len(data)==json.loads((path/"metrics.json").read_text())["combined_score"]
        candidates.append(entry)
    winner=min((e for e in candidates if e["valid"]),key=lambda e:(-e["joint"],e["worker"],e["idea"]))
    out=HERE/"frozen"
    out.mkdir(exist_ok=False)
    shutil.copyfile(root/winner["worker"]/"ideas"/winner["idea"]/"program_1/src/program.py",out/"program.py")
    report=dict(dev_n=len(data),candidates=candidates,selection=winner)
    (out/"selection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

def predict():
    program=HERE/"frozen/program.py"
    assert sha(program)==json.loads((program.parent/"selection.json").read_text())["selection"]["sha"]
    assert sha(NATIVE)==EXPECTED_INPUT
    rows=[json.loads(line) for line in NATIVE.read_text().splitlines()]
    results=[]
    for r,p in zip(rows,run(program,rows)):
        item=dict(id=r["id"],worker=p)
        for norm in (False,True):
            for user in (False,True):
                for last in (False,True):
                    name=".".join(("normalized" if norm else "literal","user" if user else "all",
                                   "last" if last else "first"))
                    item[name]=baseline(r,user=user,last=last,normalized=norm)
        results.append(item)
    dst=ARC/"predictions.jsonl"
    with dst.open("x") as f:
        for x in results:
            f.write(json.dumps(x)+"\n")
    print(len(results),sha(dst),dst)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","predict"])
    action=p.parse_args().action
    (freeze if action=="freeze" else predict)()
