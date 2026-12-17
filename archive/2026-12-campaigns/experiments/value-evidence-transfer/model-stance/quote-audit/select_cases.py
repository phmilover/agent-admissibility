"""Balanced family samples from prior independent consensus, without model outcomes."""
import hashlib,itertools,json
from pathlib import Path
H=Path(__file__).parent
D=H.parent.parent/'stance/heldout'
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
SEED="quote-only-stance-20261203-v1"
gold=list(map(json.loads,(D/'consensus.jsonl').read_bytes().splitlines()))
picked=[]
for family in sorted({r['family'] for r in gold}):
    candidates=[r for r in gold if r['family']==family and r['stance'] is not None]
    allowed=[c for c in itertools.combinations(sorted(candidates,key=lambda r:r['id']),4)
             if sum(r['source']=='rival' for r in c)==2 and len({(r['pair'],r['member']) for r in c})==4
             and len({r['stance'] for r in c})==4]
    preferred=[c for c in allowed if all(r['stance']!='other' for r in c)]
    allowed=preferred or allowed
    best=min(allowed,key=lambda c:digest(SEED+'/'+family+'/'+ '/'.join(r['id'] for r in c)));picked.extend(best)
assert len(picked)==32
(H/'selection.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(picked,key=lambda r:r['id'])))
