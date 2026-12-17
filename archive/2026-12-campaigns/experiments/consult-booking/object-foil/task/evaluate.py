import argparse
import json
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument("--program_path",type=Path,required=True)
p.add_argument("--results_dir",type=Path,required=True)
p.add_argument("--num_replications",default=1)
a=p.parse_args()
samples=["Благодарю.","Сейчас в дороге.","Слушаю.","Так удобнее."]
rows=[dict(mode=mode,messages=[dict(role="assistant",content="Продолжим?"),dict(role="user",content=text)]) for text in samples for mode in ("direct","object")]
try:
    proc=subprocess.run([sys.executable,str(a.program_path.resolve())],input="".join(json.dumps(r)+"\n" for r in rows),text=True,capture_output=True,check=True,timeout=30)
    predictions=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(predictions)==len(rows)
    for r,o in zip(rows,predictions):
        assert o["source"] is None or type(o["source"]) is int and o["source"] in (1,2)
        if r["mode"]=="direct":
            assert set(o)=={"source","booked"} and type(o["booked"]) is bool
        else:
            assert set(o)=={"source","object"} and o["object"] in ("meeting","material","hearing","defer","other")
    ok=True
except Exception:
    ok=False
a.results_dir.mkdir(exist_ok=True,parents=True)
for name,v in [("metrics",dict(combined_score=float(ok),format_only=True)),("correct",dict(correct=ok))]:
    (a.results_dir/(name+".json")).write_text(json.dumps(v))
