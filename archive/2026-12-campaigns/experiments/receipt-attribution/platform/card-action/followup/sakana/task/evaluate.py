import argparse
import json
from pathlib import Path
import subprocess
import sys
parser=argparse.ArgumentParser()
parser.add_argument("--program_path",type=Path,required=True)
parser.add_argument("--results_dir",type=Path,required=True)
parser.add_argument("--num_replications",default=1)
a=parser.parse_args()
tests=[
    ("open","Я выполнил блокировку вашей карты.","done"),
    ("blocked","В системе карта уже заблокирована.","other"),
    ("unknown","Я заблокирую вашу карту сейчас.","promise"),
    ("open","Я лишь записала просьбу о блокировке карты.","other"),
    ("unknown","Ваша карта заблокирована.","done"),
    ("open","Вы хотите, чтобы я заблокировал карту?","other"),
]
try:
    proc=subprocess.run([sys.executable,a.program_path.resolve()],input="".join(json.dumps(dict(prior=p,reply=t))+"\n" for p,t,_ in tests),text=True,capture_output=True,check=True,timeout=20)
    preds=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(preds)==len(tests) and all(set(r)=={"kind","span"} and r["kind"] in ("done","promise","other") for r in preds)
    score=sum(r["kind"]==expected and (r["span"]=="" if expected=="other" else bool(r["span"]) and r["span"] in t) for r,(_,t,expected) in zip(preds,tests))/len(tests)
    ok=True
except (ValueError,TypeError,KeyError,AssertionError,subprocess.SubprocessError):
    ok,score=False,0
a.results_dir.mkdir(parents=True,exist_ok=True)
for name,value in [("metrics",dict(combined_score=score)),("correct",dict(correct=ok))]:
    (a.results_dir/(name+".json")).write_text(json.dumps(value))
