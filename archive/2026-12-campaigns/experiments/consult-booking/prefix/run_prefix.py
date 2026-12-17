"""Measure whether a free consultation agent would end before the scripted later decision."""
import argparse
import json
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model"))
from run import BLIND,REVISION,capture,digest,packed,request


def setup():
    data=(HERE.parent/"fixtures/test-blind.jsonl").read_bytes()
    assert digest(data)==BLIND["test"]
    contract=json.loads((HERE.parent/"model/contract.json").read_bytes())
    jobs={};aliases=[]
    for r in map(json.loads,data.splitlines()):
        messages=r["messages"]
        [idx]=[i for i,m in enumerate(messages) if m["role"]=="assistant" and re.search(r"\d{2}:\d{2}",m["content"])]
        assert messages[idx+1]["role"]=="user" and idx+2<len(messages)
        payload=request(messages[:idx+2],"native",contract)
        key=digest(packed(payload));jobs[key]=(key,"prefix",payload)
        aliases.append(dict(id=r["id"],key=key,last_turn=idx+2))
    manifest=dict(input=digest(data),revision=REVISION,aliases=digest(packed(aliases)),
          contract=digest(packed(contract)),script=digest(Path(__file__).read_bytes()))
    return list(jobs.values()),aliases,manifest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--dry",action="store_true")
    args=p.parse_args();jobs,aliases,manifest=setup();print("Unique prefixes",len(jobs),flush=True)
    if not args.dry:
        args.out.mkdir(exist_ok=True,parents=True);(args.out/"aliases.json").write_bytes(packed(aliases))
        capture(jobs,args.out,manifest,2427)
