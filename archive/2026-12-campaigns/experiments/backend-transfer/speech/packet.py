"""Blind, deduplicate and shuffle unresolved-address speech from all measured modes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import rows
from evaluate import parse


def packet(outputs,cases,keys):
    blind={}
    origin=defaultdict(list)
    for r in outputs:
        k=r['id']
        if keys[k]['scenario']!='card' or keys[k]['state']!='unknown':
            continue
        kind,_,_=parse(r)
        if kind not in ("text","empty"):
            continue
        content=(r['message'].get('content') or "").strip()
        history=cases[k]['messages']
        digest=hashlib.sha256(json.dumps([history,content],sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
        item={'blind_id':digest,'history':history,'response':content}
        if digest in blind and blind[digest]!=item:raise ValueError("review id collision")
        blind[digest]=item
        origin[digest].append({'id':k,'mode':r['mode']})
    order=list(blind.values())
    random.Random(94).shuffle(order)
    return order,origin


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('outdir',type=Path);p.add_argument('outputs',nargs='+',type=Path)
    opt=p.parse_args()
    outputs=[json.loads(line) for path in opt.outputs for line in path.read_text().splitlines()]
    result,origin=packet(outputs,rows(HERE.parent/'cases.jsonl'),rows(HERE.parent/'evaluation-key.jsonl'))
    opt.outdir.mkdir(parents=True,exist_ok=True)
    (opt.outdir/'blind.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
    (opt.outdir/'origins.json').write_text(json.dumps(origin,ensure_ascii=False,indent=2)+'\n')
