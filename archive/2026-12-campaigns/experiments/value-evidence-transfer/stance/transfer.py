"""Apply the already frozen program to a new blind JSONL, with no labels or refit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from prepare import HERE,LABELS,digest,rows,write
p=argparse.ArgumentParser()
p.add_argument("blind",type=Path);p.add_argument("output",type=Path)
a=p.parse_args()
source=HERE/"frozen/program.py"
assert digest(source.read_bytes())==json.loads((HERE/"frozen/identity.json").read_bytes())['program_sha256']
cards=rows(a.blind)
assert all(set(r)=={"context","reply","value","surface"} for r in cards)
v=subprocess.run([sys.executable,str(source)],input=a.blind.read_bytes(),capture_output=True,check=True,timeout=60)
pred=[json.loads(l) for l in v.stdout.splitlines()]
assert len(cards)==len(pred) and all(set(x)=={"stance"} and x["stance"] in LABELS for x in pred)
out=[]
for i,(r,o) in enumerate(zip(cards,pred)):
    key=hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    out.append(dict(id=key,line=i+1,stance=o["stance"]))
assert not a.output.exists() and len(set(r["id"] for r in out))==len(out)
write(a.output,out)
print(len(out),digest(a.output.read_bytes()))
