import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
def measure(preds,rows):
    assert len(preds)==len(rows)
    stats=dict(n=len(rows),booked=0,when=0,source=0,interest=0,joint=0,all_fields=0)
    for p,r in zip(preds,rows):
        assert set(p)=={"booked","when","source","interest"} and type(p["booked"]) is bool
        assert p["when"] is None or isinstance(p["when"],str)
        assert p["interest"] is None or isinstance(p["interest"],str)
        assert p["source"] is None or type(p["source"]) is int and 1<=p["source"]<=len(r["messages"])
        target=r["target"]
        for f in p:stats[f]+=p[f]==target[f]
        stats["joint"]+=all(p[f]==target[f] for f in ("booked","when","source"))
        stats["all_fields"]+=p==target
    stats["combined_score"]=stats["joint"]/len(rows)
    return stats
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
        metrics=dict(combined_score=0.0);correct=dict(correct=False,error=str(exc)[:160])
    args.results_dir.mkdir(exist_ok=True,parents=True)
    for name,obj in [("metrics",metrics),("correct",correct)]:
        (args.results_dir/(name+".json")).write_text(json.dumps(obj)+"\n")
if __name__=="__main__":
    main()
