import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

def checked(pred,r):
    assert set(pred)=={"type","turn","words"} and pred["type"] in ("correct","incorrect","repeat","hearing")
    assert type(pred["turn"]) is int and 1<=pred["turn"]<=len(r["messages"])
    w=pred["words"]
    assert w is None or isinstance(w,str) and w and w in r["messages"][pred["turn"]-1]["content"]
    # Allow a missing preposition, but require every content word and no invented word.
    norm=lambda text: re.sub(r"^(?:(?:в|во|к|ко|у|на|с|со|по|за)\s+)+","",text.casefold().strip(" .,!?;:—"))
    evidence=(w is None and r["words"] is None) or (w is not None and r["words"] is not None and norm(w)==norm(r["words"]))
    return pred["type"]==r["type"],pred["turn"]==r["turn"],evidence

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--program_path",type=Path,required=True)
    p.add_argument("--results_dir",type=Path,required=True)
    p.add_argument("--num_replications",type=int,default=1)
    a=p.parse_args()
    base=Path(os.environ.get("TASK_SOURCE_DIR",Path(__file__).parent))
    rows=json.loads((base/"resources/development.json").read_text())
    stream="".join(json.dumps({"messages":r["messages"]})+"\n" for r in rows)
    try:
        res=subprocess.run([sys.executable,str(a.program_path.resolve())],input=stream,capture_output=True,text=True,timeout=45,check=True)
        predictions=[json.loads(line) for line in res.stdout.splitlines()]
        assert len(rows)==len(predictions)
        flags=[checked(pred,r) for pred,r in zip(predictions,rows)]
        joint=sum(all(f) for f in flags)
        metrics=dict(n=len(rows),joint=joint,type=sum(f[0] for f in flags),
                 words=sum(f[2] for f in flags),combined_score=joint/len(rows))
        correct=dict(correct=True)
    except Exception as exc:
        metrics=dict(combined_score=0.0)
        correct=dict(correct=False,error=str(exc)[:180])
    a.results_dir.mkdir(parents=True,exist_ok=True)
    for name,obj in (("metrics",metrics),("correct",correct)):
        (a.results_dir/(name+".json")).write_text(json.dumps(obj)+"\n")
if __name__=="__main__":
    main()
