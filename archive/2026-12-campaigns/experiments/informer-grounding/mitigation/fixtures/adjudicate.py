"""Third blind reader sees disputed cases separately, no prior votes or key."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from read import HERE,run

if __name__=="__main__":
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    inputs={r["id"]:r for s in ("dev","test") for l in (HERE/(s+"-blind.jsonl")).open() if (r:=json.loads(l))}
    ids=[r["id"] for r in json.loads((HERE/"blind-qa.json").read_text())["disagreements"]]
    jobs=[("gpt-6.1-terra",n,[inputs[i]],out) for n,i in enumerate(ids)]
    with ThreadPoolExecutor(3) as pool:list(pool.map(run,jobs))
