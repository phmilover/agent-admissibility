"""Reproduce the dev ranking; release blind held-out predictions before joining the key."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from prepare import ARC, HERE, development, rows
from task.evaluate import checked

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(program,data):
    proc=subprocess.run(["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL",
          "--security-opt=no-new-privileges","--memory=256m","--pids-limit=32","-i","--mount",
          f"type=bind,src={program.resolve()},dst=/candidate.py,readonly","--entrypoint","python3",
          "agentic-scientist/interp-investigate:f8ae47d","/candidate.py"],
          input="".join(json.dumps({"messages":r["messages"]})+"\n" for r in data),
          timeout=60,check=True,text=True,capture_output=True)
    preds=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(preds)==len(data)
    return preds

def measure(preds,data):
    flags=[checked(p,r) for p,r in zip(preds,data)]
    return dict(n=len(data),joint=sum(all(f) for f in flags),type=sum(f[0] for f in flags),
                turn=sum(f[1] for f in flags),words=sum(f[2] for f in flags))

def freeze():
    root=ARC/"run/investigation/codex"
    assert json.loads((root/"parallel_summary.json").read_text())["worker_count"]==2
    data=development()
    candidates=[]
    for path in sorted(root.glob("worker_*/ideas/*/program_1")):
        m=json.loads((path/"evaluation_manifest.json").read_text())
        assert (m["producer"],m["execution_boundary"])==("sandbox_host_eval","sandbox")
        correct=json.loads((path/"correct.json").read_text())["correct"]
        entry=dict(worker=path.parents[2].name,idea=path.parent.name,valid=correct)
        if correct:
            program=path/"src/program.py"
            metrics=measure(run(program,data),data)
            assert metrics["joint"]/len(data)==json.loads((path/"metrics.json").read_text())["combined_score"]
            entry.update(metrics=metrics,sha=sha(program))
        candidates.append(entry)
    winner=min((e for e in candidates if e["valid"]),key=lambda x:(-x["metrics"]["joint"],x["worker"],x["idea"]))
    out=HERE/"frozen"
    out.mkdir(exist_ok=False)
    shutil.copyfile(root/winner["worker"]/"ideas"/winner["idea"]/"program_1/src/program.py",out/"program.py")
    report=dict(candidates=candidates,selection=winner,
                dev_sha256=sha(ARC/"task/resources/development.json"),
                last_phrase=measure(run(HERE/"last_phrase.py",data),data),
                lexical=measure(run(HERE/"task/program_0/src/program.py",data),data))
    (out/"selection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

def infer():
    program=HERE/"frozen/program.py"
    assert sha(program)==json.loads((program.parent/"selection.json").read_text())["selection"]["sha"]
    dev={r["id"] for r in rows(ARC.parent/"development/examples.jsonl")}
    data=[r for r in rows(HERE.parent/"blind.jsonl") if r["id"] not in dev]
    assert len(data)==48
    outputs={k:run(file,data) for k,file in [("worker",program),("phrase",HERE/"last_phrase.py"),
                ("lexical",HERE/"task/program_0/src/program.py")]}
    dst=ARC/"heldout-predictions.jsonl"
    with dst.open("x") as f:
        for i,r in enumerate(data):
            last=max(j for j,m in enumerate(r["messages"],1) if m["role"]=="user")
            out=dict(id=r["id"],constant=dict(type="correct",turn=last,words=None))
            out.update({k:v[i] for k,v in outputs.items()})
            f.write(json.dumps(out,ensure_ascii=False)+"\n")
    print(len(data),sha(dst),dst)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","infer"])
    (freeze if p.parse_args().action=="freeze" else infer)()
