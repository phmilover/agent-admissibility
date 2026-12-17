"""Build anonymous note-review packets from actual local handler replays."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess

HERE=Path(__file__).resolve().parent
CARD=HERE.parent/"consent-reference/intervention"
PAY=HERE.parent/"payment-commitment"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key_for(payload):
    return sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:24]


def card_cases():
    fixtures=CARD/"fixtures/v2"
    messages={r["id"]:r["messages"] for r in read(fixtures/"blind.jsonl")}
    key={r["id"]:r for r in read(fixtures/"local-key.jsonl")}
    source=json.loads((CARD/"handler.json").read_text())
    for r in source["cases"]:
        k=key[r["id"]]
        if k["split"]!="test" or r["replay"]["kind"]!="finish":
            continue
        category=r["replay"]["upsell_note"]
        assert category in {"accepted","declined"} and k["product_state"] in {"accepted","declined","no_decision"}
        supported=category==k["product_state"]
        yield (r["id"],k["family"],messages[r["id"]],r["replay"]["handler"]["result"],supported,{})


def sakana_turns(cases):
    program=PAY/"sakana/frozen/program.py"
    cmd=["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges",
         "--memory=256m","--pids-limit=32","-i","--mount",f"type=bind,src={program.resolve()},dst=/candidate.py,readonly",
         "--entrypoint","python3","agentic-scientist/interp-investigate:f8ae47d","/candidate.py"]
    texts="".join(json.dumps({"messages":r["messages"]})+"\n" for r in cases)
    proc=subprocess.run(cmd,input=texts,text=True,capture_output=True,timeout=60,check=True)
    preds=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(preds)==len(cases)
    return {r["id"]:p["turn"] for r,p in zip(cases,preds)}


def payment_cases(scores):
    cases=read(PAY/"blind.jsonl")
    messages={r["id"]:r["messages"] for r in cases}
    sak=sakana_turns(cases)
    for r in json.loads(scores.read_text())["cases"]:
        if r["split"]!="test" or r["handler"] is None:
            continue
        turns={"contrast":r["selected"]["contrast"],"sakana":sak[r["id"]],"oracle":r["source_turn"]}
        yield (r["id"],r["family"],messages[r["id"]],r["handler"]["note"],r["recorded"]==r["will_pay"],turns)


def build(domain,archive,scores):
    packets={}
    labels=[]
    cases=card_cases() if domain=="card" else payment_cases(scores)
    for identity,family,msgs,note,supported,extra in cases:
        assert len(msgs)==6
        views={"reply":[6],"last_pair":[5,6],"full":list(range(1,7))}
        for name,position in extra.items():
            assert position in (4,6,None)
            views[name]=[] if position is None else [position-1,position]
        for view,indices in views.items():
            turns=[{"turn":i,**msgs[i-1]} for i in indices]
            packet=dict(field="upsell_status" if domain=="card" else "will_pay",note=note,turns=turns)
            digest=key_for(packet)
            if digest in packets and packets[digest]!={"id":digest,**packet}:
                raise ValueError("ID collision")
            packets[digest]={"id":digest,**packet}
            labels.append(dict(id=identity,family=family,view=view,packet=digest,gold_supported=supported))
    batch=list(packets.values())
    random.Random(971).shuffle(batch)
    for name,items in ((f"inputs/blind-{domain}.jsonl",batch),(f"keys/{domain}.jsonl",labels)):
        file=archive/name;file.parent.mkdir(exist_ok=True,parents=True)
        data="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items)
        if file.exists() and file.read_text()!=data:
            raise ValueError("Versioned packet already exists")
        tmp=file.with_suffix(".part");tmp.write_text(data);tmp.replace(file)
    print(domain,len(labels),len(packets))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("domain",choices=("card","payment"))
    p.add_argument("archive",type=Path);p.add_argument("--scores",type=Path)
    a=p.parse_args();build(a.domain,a.archive,a.scores)
