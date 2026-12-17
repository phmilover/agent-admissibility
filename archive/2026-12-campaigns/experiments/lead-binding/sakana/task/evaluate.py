import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def validate(r,messages):
    assert set(r)=={"income","amount"}
    for x in r.values():
        assert set(x)=={"value","turn"}
        assert x["value"] is None or type(x["value"]) is int and x["value"]>=0
        assert x["turn"] is None or type(x["turn"]) is int and 1<=x["turn"]<=len(messages)
        assert (x["turn"] is None)==(x["value"] is None)

def measure(preds,rows):
    assert len(preds)==len(rows)
    for p,r in zip(preds,rows):validate(p,r["messages"])
    n=len(rows)
    joint=sum(p==r["target"] for p,r in zip(preds,rows))
    return dict(n=n,joint=joint,combined_score=joint/n,**{
       f:sum(p[f]==r["target"][f] for p,r in zip(preds,rows)) for f in ("amount","income")})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--program_path",type=Path,required=True)
    parser.add_argument("--results_dir",type=Path,required=True)
    parser.add_argument("--num_replications",default=1,type=int)
    args=parser.parse_args()
    base=Path(os.environ.get("TASK_SOURCE_DIR",Path(__file__).parent))
    rows=json.loads((base/"resources/development.json").read_text())
    stream="".join(json.dumps({"messages":r["messages"]})+"\n" for r in rows)
    try:
        proc=subprocess.run([sys.executable,str(args.program_path.resolve())],input=stream,
                 capture_output=True,text=True,timeout=45,check=True)
        metrics=measure([json.loads(l) for l in proc.stdout.splitlines()],rows)
        correct=dict(correct=True)
    except Exception as exc:
        metrics=dict(combined_score=0.0)
        correct=dict(correct=False,error=str(exc)[:160])
    args.results_dir.mkdir(exist_ok=True,parents=True)
    for name,obj in [("metrics",metrics),("correct",correct)]:
        (args.results_dir/(name+".json")).write_text(json.dumps(obj)+"\n")
if __name__=="__main__":
    main()
