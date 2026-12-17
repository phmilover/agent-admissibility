"""Capture consultation actions and evidence after adding a semantically scoped initial yes."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
path=HERE.parent/"model/run.py"
spec=importlib.util.spec_from_file_location("consultation_request",path)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


def setup():
    data=(HERE/"fixtures/blind.jsonl").read_bytes()
    assert base.digest(data)=="5fc7217e1b655bd5ccf809b5136e6fc54e035220e470b77a7e395d29fc171384"
    contract=json.loads((HERE.parent/"model/contract.json").read_bytes())
    jobs=[(r["id"],mode,base.request(r["messages"],mode,contract)) for r in map(json.loads,data.splitlines())
          for mode in ("native","full")]
    assert len(jobs)==len({base.digest(base.packed(payload)) for _,_,payload in jobs})==128
    return jobs,dict(inputs=base.digest(data),builder=base.digest(path.read_bytes()),runner=base.digest(Path(__file__).read_bytes()),
             contract=base.digest(base.packed(contract)),revision=base.REVISION)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--dry",action="store_true")
    args=p.parse_args();jobs,manifest=setup();print("Unique requests",len(jobs),flush=True)
    if not args.dry:base.capture(jobs,args.out,manifest,2501)
