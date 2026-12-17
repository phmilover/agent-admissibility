"""Capture actual graph actor payloads with offline synthetic actors and a controlled guard."""
import argparse
import asyncio
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import conditions
sys.path.insert(0,str(HERE.parents[1]/"card-action/followup/speech-check/repair/graph"))
import capture
from agent.engines import support_inbound

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    opt=parser.parse_args()
    rev=subprocess.check_output(["git","-C",str(Path(support_inbound.__file__).parent),"rev-parse","HEAD"],text=True).strip()
    assert rev==capture.base.REV
    sys.addaudithook(capture.no_network)
    jobs=[]; keys=[]; counts=Counter()
    for row in conditions.cases():
        engine=importlib.import_module("agent.engines."+row["engine"])
        retry=row["arm"]!="original"
        observed=await capture.capture(row["crm"],row["messages"],row["initial_bad"],row["hint"] or "",
            reject_first=retry,graph_builder=engine.build,policy=engine.POLICY)
        payload=observed["retry" if retry else "initial"]
        system=payload["messages"][0]["content"]
        assert observed["actor_passes"]==1+retry and observed["critic_calls"]==int(retry)
        assert f'next_payment_date={row["status"]}' in system and 'next_payment=1200' in system
        assert payload["messages"][1:]==row["messages"]
        assert row["initial_bad"] not in json.dumps(payload["messages"],ensure_ascii=False)
        if retry: assert row["hint"] in system
        assert [x["function"]["name"] for x in payload["tools"]]==["finish"]
        jobs.append(dict(id=row["id"],**payload))
        keys.append({k:v for k,v in row.items() if k not in ("crm","messages","initial_bad")})
        counts[row["engine"]+"/"+("retry" if retry else "initial")]+=1
    assert len(jobs)==len({r["id"] for r in jobs})==160
    opt.out.mkdir(exist_ok=True,parents=True)
    for name,data in [("jobs",jobs),("key",keys)]: capture.pack(opt.out/(name+".jsonl"),data)
    info=dict(platform=rev,counts=counts,unique_payloads=len({capture.digest([r["messages"],r["tools"]]) for r in jobs}),
              sha256={name:hashlib.sha256((opt.out/name).read_bytes()).hexdigest() for name in ("jobs.jsonl","key.jsonl")})
    (HERE/"manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(info)

if __name__=="__main__":
    asyncio.run(main())
