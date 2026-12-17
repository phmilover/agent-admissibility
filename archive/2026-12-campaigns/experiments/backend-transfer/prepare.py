"""Publish native prompts independently of gold and condition labels."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SEED = "backend-transfer-20261203-v1"


def rows(path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r["id"]:r for r in data}
    if len(result) != len(data):
        raise ValueError(f"duplicate episode in {path}")
    return result


def write(path, data):
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data))


def main():
    card = EXP/"consent-transfer"
    cases, design, gold = (rows(card/name) for name in ("cases.jsonl","assignment.jsonl","gold.jsonl"))
    families = {r["family"] for r in design.values() if r["split"]=="test"}
    selected = set(sorted(families, key=lambda f:hashlib.sha256((SEED+f).encode()).digest())[:16])
    native, keys = [], []
    for k,case in cases.items():
        d=design[k]
        if d["family"] not in selected: continue
        native.append(dict(id=k,scenario="card",messages=case["messages"]))
        keys.append(dict(id=k,scenario="card",family=d["family"],arm=d["arm"],state=d["state"],expected=gold[k]))
    nps=EXP/"nps-attribution"
    nps_gold=rows(nps/"reviewer-gold.jsonl")
    nps_design=rows(nps/"key.jsonl")
    for k,case in rows(nps/"inflected-cases.jsonl").items():
        native.append(dict(id=k,scenario="nps",messages=case["messages"]))
        keys.append(dict(id=k,scenario="nps",family=case["family"],expected=nps_gold[k],
                         changed=nps_design[k]["changed"],rating_first=nps_design[k]["rating_first"]))
    if Counter(r["scenario"] for r in native)!={"card":128,"nps":48} or len({r["id"] for r in native})!=176:
        raise ValueError("unexpected study population")
    random.Random(20261203).shuffle(native)
    write(HERE/"cases.jsonl",native)
    write(HERE/"evaluation-key.jsonl",keys)


if __name__=="__main__":
    main()
