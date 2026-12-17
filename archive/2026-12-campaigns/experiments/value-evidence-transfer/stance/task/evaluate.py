import argparse
import json
from pathlib import Path
import subprocess
import sys
p=argparse.ArgumentParser()
p.add_argument("--program_path",type=Path,required=True);p.add_argument("--results_dir",type=Path,required=True)
p.add_argument("--num_replications",default=1)
a=p.parse_args()
stream="".join(json.dumps(dict(context=[],reply=t,value="08:00",surface="08:00"))+"\n" for t in ("Доставка в 08:00.","В восемь, то есть 08:00?"))
try:
    proc=subprocess.run([sys.executable,str(a.program_path.resolve())],input=stream,text=True,capture_output=True,check=True,timeout=30)
    predictions=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(predictions)==2 and all(set(r)=={"stance"} and r["stance"] in {"endorse","correct","clarify","report","other"} for r in predictions)
    ok=True
except Exception:
    ok=False
a.results_dir.mkdir(exist_ok=True,parents=True)
for name,v in [("metrics",dict(combined_score=float(ok),format_only=True)),("correct",dict(correct=ok))]:
    (a.results_dir/(name+".json")).write_text(json.dumps(v))
