"""Reproduce the two genuine sandbox evaluations and choose before test inference."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from prepare import ARC,FIX,HERE,read,sha
from task.evaluate import measure
from baselines import predict as baseline

def run(program,rows):
    proc=subprocess.run(["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL",
          "--security-opt=no-new-privileges","--memory=256m","--pids-limit=32","-i","--mount",
          f"type=bind,src={program.resolve()},dst=/candidate.py,readonly","--entrypoint","python3",
          "agentic-scientist/interp-investigate:f8ae47d","/candidate.py"],
          input="".join(json.dumps({"messages":r["messages"]})+"\n" for r in rows),
          timeout=60,check=True,text=True,capture_output=True)
    preds=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(preds)==len(rows)
    return preds

def freeze():
    root=ARC/"run/investigation/codex"
    assert json.loads((root/"parallel_summary.json").read_text())["worker_count"]==2
    source=ARC/"task/resources/development.json"
    data=json.loads(source.read_text())
    candidates=[]
    for p in sorted(root.glob("worker_*/ideas/*/program_1")):
        m=json.loads((p/"evaluation_manifest.json").read_text())
        assert (m["producer"],m["execution_boundary"])==("sandbox_host_eval","sandbox")
        correct=json.loads((p/"correct.json").read_text())["correct"]
        entry=dict(worker=p.parents[2].name,idea=p.parent.name,valid=correct)
        if correct:
            program=p/"src/program.py";metrics=measure(run(program,data),data)
            assert metrics["combined_score"]==json.loads((p/"metrics.json").read_text())["combined_score"]
            entry.update(metrics=metrics,sha=sha(program))
        candidates.append(entry)
    winner=min((e for e in candidates if e["valid"]),key=lambda x:(-x["metrics"]["joint"],x["worker"],x["idea"]))
    out=HERE/"frozen";out.mkdir(exist_ok=False)
    shutil.copyfile(root/winner["worker"]/"ideas"/winner["idea"]/"program_1/src/program.py",out/"program.py")
    report=dict(candidates=candidates,selection=winner,development_sha256=sha(source),
         controls={m:measure([baseline(r["messages"],m) for r in data],data) for m in ("first","latest","magnitude","lexical","lexical_dev")})
    (out/"selection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

def infer():
    program=HERE/"frozen/program.py"
    assert sha(program)==json.loads((program.parent/"selection.json").read_text())["selection"]["sha"]
    data=read(FIX/"test-blind.jsonl");assert len({r["id"] for r in data})==len(data)==72
    selected=run(program,data)
    file=ARC/"test-predictions.jsonl"
    with file.open("x") as f:
        for r,p in zip(data,selected):
            out=dict(id=r["id"],worker=p,**{m:baseline(r["messages"],m) for m in ("first","latest","magnitude","lexical","lexical_dev")})
            f.write(json.dumps(out)+"\n")
    print("test predictions",len(data),sha(file))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("freeze","infer"))
    (freeze if p.parse_args().action=="freeze" else infer)()
