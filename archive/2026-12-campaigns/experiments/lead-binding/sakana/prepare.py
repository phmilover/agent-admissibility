"""Construct an isolated worker package using only the two dev files."""
import hashlib
import json
from pathlib import Path
import random
import shutil
HERE=Path(__file__).resolve().parent
FIX=HERE.parent/"fixtures"
ARC=Path.home()/"bm-work/sites/admissibility-lead-binding-20261203/sakana"

def read(p):
    return [json.loads(l) for l in p.open()]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def target(k):
    return {f:dict(value=k["values"][f],turn=k["sources"][f]) for f in ("income","amount")}

def main():
    source=FIX/"dev-blind.jsonl"
    key=FIX/"dev-key.jsonl"
    data={r["id"]:r["messages"] for r in read(source)}
    keys=read(key)
    assert len(data)==len(keys)==72 and set(data)=={k["id"] for k in keys}
    assert {k["split"] for k in keys}=={"dev"} and len({k["family"] for k in keys})==6
    rows=[dict(messages=data[k["id"]],target=target(k)) for k in keys]
    random.Random(401).shuffle(rows)
    ARC.mkdir(exist_ok=True,parents=True)
    dst=ARC/"task"
    shutil.copytree(HERE/"task",dst)
    (dst/"resources").mkdir()
    file=dst/"resources/development.json"
    file.write_text(json.dumps(rows,ensure_ascii=False)+"\n")
    print("dev",sha(source),sha(key),sha(file))
if __name__=="__main__":
    main()
