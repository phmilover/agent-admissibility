"""Evaluate the frozen native and full-evidence requests on the separate competition test."""
import argparse
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model"))
from run import REVISION, capture, digest, packed, request

def setup():
    blind=(HERE/"blind.jsonl").read_bytes()
    assert digest(blind)=="4bd85c6180aa7378a357b2dd27bbeb252f4e8ac2b0f95d4428348e15eb50c06a"
    contract=json.loads((HERE.parent/"model/contract.json").read_bytes())
    jobs=[(r["id"],m,request(r["messages"],m,contract))
          for r in map(json.loads,blind.splitlines()) for m in ("native","full")]
    assert len(jobs)==len({digest(packed(j[2])) for j in jobs})==96
    manifest=dict(blind=digest(blind),revision=REVISION,contract=digest(packed(contract)),
            bridge=digest(Path(__file__).read_bytes()),request_builder=digest((HERE.parent/"model/run.py").read_bytes()))
    return jobs,manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--dry",action="store_true")
    args=p.parse_args();jobs,manifest=setup();print("Unique requests",len(jobs),flush=True)
    if not args.dry:capture(jobs,args.out,manifest,4144)
