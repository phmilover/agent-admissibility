import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", type=Path, required=True)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--num_replications", type=int, default=1)
    args = parser.parse_args()
    base = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
    rows = json.loads((base/"resources/development.json").read_text())
    stream = "".join(json.dumps(r["input"])+"\n" for r in rows)
    try:
        proc = subprocess.run([sys.executable,str(args.program_path.resolve())],input=stream,
                              capture_output=True,text=True,timeout=45,check=True)
        predictions = [json.loads(line) for line in proc.stdout.splitlines()]
        assert len(rows)==len(predictions)
        for out,row in zip(predictions,rows):
            assert set(out)=={"value","turn"}
            assert out["value"] in [None]+row["input"]["candidates"]
            assert out["turn"] is None or type(out["turn"]) is int and out["turn"] in {t["turn"] for t in row["input"]["turns"]}
        joint=sum(out==row["target"] for out,row in zip(predictions,rows))
        value=sum(out["value"]==row["target"]["value"] for out,row in zip(predictions,rows))
        metrics=dict(n=len(rows),joint=joint,value=value,combined_score=joint/len(rows))
        correct=dict(correct=True)
    except Exception as exc:
        metrics=dict(combined_score=0.0)
        correct=dict(correct=False,error=str(exc)[:160])
    args.results_dir.mkdir(exist_ok=True,parents=True)
    for name,obj in [("metrics",metrics),("correct",correct)]:
        (args.results_dir/(name+".json")).write_text(json.dumps(obj)+"\n")
if __name__=="__main__":
    main()
