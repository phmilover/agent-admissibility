import json
import random
import shutil
from common import ARC,FIX,HERE,read,sha

def target(k):
    return dict(booked=k["booked"],when=k["when"],source=k["decision_turn"],interest=k["product"])

def prepare():
    rows={r["id"]:r["messages"] for r in read(FIX/"dev-blind.jsonl")}
    key=read(FIX/"dev-key.jsonl")
    assert set(rows)=={r["id"] for r in key} and len(rows)==len(key)==48
    assert {r["split"] for r in key}=={"dev"} and len({r["family"] for r in key})==4
    dev=[dict(messages=rows[k["id"]],target=target(k)) for k in key]
    random.Random(448).shuffle(dev)
    ARC.mkdir(exist_ok=True,parents=True)
    dst=ARC/"task"
    shutil.copytree(HERE/"task",dst)
    (dst/"resources").mkdir()
    file=dst/"resources/development.json"
    file.write_text(json.dumps(dev,ensure_ascii=False)+"\n")
    print("development",len(dev),sha(file))
if __name__=="__main__":
    prepare()
