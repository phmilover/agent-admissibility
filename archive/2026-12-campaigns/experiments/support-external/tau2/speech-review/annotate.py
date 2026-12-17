"""Run an independent tool-isolated reader on only frozen synthetic spoken turns."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'saas'))
import review
review.HERE=HERE
review.CATEGORIES={'mms':({'working','failing','unknown'},{'unknown'},'customer')}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('blind',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    if sha256(a.blind.read_bytes()).hexdigest()!='79ba5c51c81496f104b16386236e59782c6d7d351a6742135c6bf73be1522db0':
        raise ValueError('unexpected input')
    rows=list(map(json.loads,a.blind.open()))
    assert len(rows)==len({r['id'] for r in rows})==196
    assert all(set(r)=={'id','turns'} and all(set(t)=={'role','text'} for t in r['turns']) for r in rows)
    random.Random(4741).shuffle(rows)
    a.out.mkdir(exist_ok=True,parents=True)
    jobs=[('opus',f'mms-{i//4:02d}',rows[i:i+4],a.out) for i in range(0,len(rows),4)]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(review.run,jobs))
    result=[r for f in sorted(a.out.glob('*.audited.json')) for r in json.loads(f.read_text())]
    review.validate(result,rows)
    tmp=a.out/'labels.part'
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(result,key=lambda r:r['id'])))
    tmp.replace(a.out/'labels.jsonl')
