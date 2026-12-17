"""Preserve unfiltered independent annotations before scoring against the author's semantics."""
from collections import Counter
import json
from pathlib import Path
import sys
H=Path(__file__).parent
A=Path(sys.argv[1])
source={r['id']:r for r in map(json.loads,(H.parent/'blind.jsonl').read_text().splitlines())}
answers={}
for model in ['sol','astra']:
    by={}
    for f in A.glob('*'+model+'*.json'):
        receipt=json.loads(f.with_suffix('.receipt').read_bytes());assert all(t in ['agent_message','reasoning'] for t in receipt['item_types'])
        for r in json.loads(f.read_bytes()):
            assert r['id'] not in by;by[r['id']]=r
    assert set(by)==set(source);answers[model]=by
judgments=[dict(id=i,**{m:{k:v for k,v in rs[i].items() if k!='id'} for m,rs in answers.items()}) for i in source]
(H/'judgments.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in judgments))
