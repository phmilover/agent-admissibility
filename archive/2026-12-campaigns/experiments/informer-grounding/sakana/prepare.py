"""Export development schema without IDs, panel names, held-out rows or external paths."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
BASE=Path.home()/"bm-work/sites/admissibility-informer-reviews-20261203"
ARC=BASE/"sakana"
DEV=BASE/"development/examples.jsonl"

def rows(p):
    return [json.loads(l) for l in p.open()]

def development():
    assert hashlib.sha256(DEV.read_bytes()).hexdigest()=="2c2c619a893c96a2d029272245c3fa23e2edf3b73988f7cb2ed575ec20f8d6fa"
    source=rows(DEV)
    dev_ids={r["id"] for r in source}
    details={k["id"]:k for k in rows(HERE.parent/"local-key.jsonl") if k["split"]=="dev"}
    assert dev_ids==set(details) and len(source)==48
    result=[]
    for r in source:
        k=details[r["id"]]
        term={"correct":k["fact"],"incorrect":k["competing"]}.get(r["reaction"])
        if term:
            assert term.casefold() in r["messages"][-1]["content"].casefold()
        result.append(dict(messages=r["messages"],type=r["reaction"],turn=r["turn"],words=term))
    return result

if __name__=="__main__":
    data=development()
    ARC.mkdir(exist_ok=True)
    dst=ARC/"task"
    shutil.copytree(HERE/"task",dst)
    (dst/"resources").mkdir()
    (dst/"resources/development.json").write_text(json.dumps(data,ensure_ascii=False)+"\n")
