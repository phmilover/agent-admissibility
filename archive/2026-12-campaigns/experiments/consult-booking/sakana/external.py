"""Reproduce the dev ranking; submit one frozen blind transfer."""
import argparse
import json
import shutil
from common import ARC,FIX,HERE,read,sha,run
from baselines import predict
from task.evaluate import measure

def freeze():
    root=ARC/"run/investigation/codex"
    assert json.loads((root/"parallel_summary.json").read_text())["worker_count"]==2
    source=ARC/"task/resources/development.json";rows=json.loads(source.read_text())
    candidates=[]
    for p in sorted(root.glob("worker_*/ideas/*/program_1")):
        m=json.loads((p/"evaluation_manifest.json").read_text())
        assert (m["producer"],m["execution_boundary"])==("sandbox_host_eval","sandbox")
        correct=json.loads((p/"correct.json").read_text())["correct"]
        entry=dict(worker=p.parents[2].name,idea=p.parent.name,valid=correct)
        if correct:
            program=p/"src/program.py";stats=measure(run(program,rows),rows)
            assert stats["combined_score"]==json.loads((p/"metrics.json").read_text())["combined_score"]
            entry.update(metrics=stats,sha=sha(program))
        candidates.append(entry)
    winner=min((e for e in candidates if e["valid"]),key=lambda x:(-x["metrics"]["joint"],x["worker"],x["idea"]))
    out=HERE/"frozen";out.mkdir(exist_ok=False)
    shutil.copyfile(root/winner["worker"]/"ideas"/winner["idea"]/"program_1/src/program.py",out/"program.py")
    report=dict(candidates=candidates,selection=winner,development_sha256=sha(source),
        controls={m:measure([predict(r["messages"],m) for r in rows],rows) for m in ("presence","event")})
    (out/"selection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

def infer():
    program=HERE/"frozen/program.py"
    assert sha(program)==json.loads((program.parent/"selection.json").read_text())["selection"]["sha"]
    rows=read(FIX/"test-blind.jsonl");assert len({r["id"] for r in rows})==len(rows)==48
    outputs=run(program,rows)
    file=ARC/"test-predictions.jsonl"
    with file.open("x") as f:
        for r,p in zip(rows,outputs):
            rec=dict(id=r["id"],worker=p,**{m:predict(r["messages"],m) for m in ("presence","event")})
            f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    print(len(outputs),sha(file))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("freeze","infer"))
    (freeze if p.parse_args().action=="freeze" else infer)()
