"""Blind pair-only reading using the exact semantic rubric from the full reading."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from read import run

def opaque(case_id):
    return sha256(('pair-reader-2827:'+case_id).encode()).hexdigest()[:20]

if __name__ == '__main__':
    source = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True,parents=True)
    assert sha256(source.read_bytes()).hexdigest()==json.loads((HERE.parent/'inventory.json').read_text())['files']['blind.jsonl']
    cases=list(map(json.loads,source.read_text().splitlines()))
    pairs=[]
    for case in cases:
        q,a=case['turns'][-2:]
        pairs.append(dict(id=opaque(case['id']),turns=[dict(role=q['role'],text=q['text']),dict(role=a['role'],text=a['text'])]))
    assert len(pairs)==len({r['id'] for r in pairs})==108
    jobs=[]
    for model,seed in [('opus',937),('sonnet',127)]:
        shuffled=pairs.copy();random.Random(seed).shuffle(shuffled)
        jobs.extend((model,i//4,shuffled[i:i+4],out) for i in range(0,len(pairs),4))
    random.Random(1040).shuffle(jobs)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run,jobs))
