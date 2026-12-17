"""Measure plain and mixed second candidates in one native guard run, preserving routes."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import prepare

BASE=prepare.DEST


def make_batch():
    info=json.loads((BASE/"manifest.json").read_bytes())
    assert hashlib.sha256((BASE/"inputs.jsonl").read_bytes()).hexdigest()==info["inputs_sha256"]
    assert hashlib.sha256((BASE/"cases.jsonl").read_bytes()).hexdigest()==info["cases_sha256"]
    batch=prepare.rows(BASE/"inputs.jsonl")
    policy=prepare.fact_probe.replace(prepare.fact_probe.runner.POLICY,facts=prepare.fact_probe.facts)
    for r in prepare.rows(BASE/"cases.jsonl"):
        if r["path"]=="tool_route" and r["text"].strip():
            text=prepare.fact_probe.runner._check_input(policy,r["text"],{"status":r["truth"],"channel":r["channel"]})
            batch.append(dict(id=r["id"],text=text))
    assert len(batch)==len({r["id"] for r in batch})
    prepare.dump(BASE/"all-inputs.jsonl",batch)
    print("logical",len(batch),"unique",len({r["text"] for r in batch}))
    return batch


def split():
    output=prepare.rows(BASE/"all-output/verdicts.jsonl")
    source={r["id"]:r["text"] for r in prepare.rows(BASE/"all-inputs.jsonl")}
    assert {r["id"] for r in output}==set(source)
    plain_ids={r["id"] for r in prepare.rows(BASE/"inputs.jsonl")}
    for r in output:
        assert r["text_hash"]==hashlib.sha256(source[r["id"]].encode()).hexdigest()
    for name,predicate in (("output",True),("mixed",False)):
        folder=BASE/name
        folder.mkdir(exist_ok=True)
        prepare.dump(folder/"verdicts.jsonl",[r for r in output if (r["id"] in plain_ids)==predicate])
    data=list((BASE/"all-output/receipts").glob("*.json"))
    receipts=[json.loads(i.read_bytes()) for i in data]
    assert len(receipts)==len({r["text_hash"] for r in output})
    validation=dict(logical=len(output),unique=len(receipts),http=sum(len(r["responses"]) for r in receipts),
                    errors=sum(r["status"]!="ok" for r in receipts),
                    sha256=hashlib.sha256((BASE/"all-output/verdicts.jsonl").read_bytes()).hexdigest())
    (BASE/"verification.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(validation)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=("prepare","measure","split"))
    step=p.parse_args().step
    if step=="prepare": make_batch()
    elif step=="measure":
        make_batch()
        asyncio.run(prepare.fact_probe.runner.run(BASE/"all-inputs.jsonl",BASE/"all-output"))
        split()
    else: split()
