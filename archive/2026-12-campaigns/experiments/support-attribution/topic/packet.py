"""Blind a public topic audit and retain the mode map locally."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def packet(scored, cases):
    contents, origins = {}, {}
    for r in scored["rows"]:
        if r["actual"] is None:
            continue
        item = {"messages":cases[r["id"]]["messages"], "topic":r["actual"]["topic"]}
        digest = hashlib.sha256(json.dumps(item,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:18]
        if digest in contents and contents[digest] != item:
            raise ValueError("colliding blind items")
        contents[digest] = item
        origins.setdefault(digest,[]).append(dict(id=r["id"],mode=r["mode"]))
    order = list(contents)
    random.Random(37).shuffle(order)
    return [dict(audit_id=k,**contents[k]) for k in order], origins


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native","cases","out"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    cases = {r["id"]:r for r in map(json.loads,a.cases.open())}
    blind, origins = packet(json.loads(a.native.read_text()),cases)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out / "blind.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in blind))
    (a.out / "origins.json").write_text(json.dumps(origins,indent=2))
