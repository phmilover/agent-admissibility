"""Seal independent readings and source receipts before opening the author's key."""
import sys,json
from pathlib import Path
from hashlib import sha256
here=Path(__file__).parent
d=Path(sys.argv[1])
ids={r['id'] for r in map(json.loads,(here.parent/'blind.jsonl').read_text().splitlines())}
out=[]
for model in ['gpt-6.2-sol','gpt-6.2-astra']:
    seen=set()
    for f in sorted(d.glob(model+'-??.json')):
        receipt=json.loads(f.with_suffix('.receipt').read_text())
        assert all(t in ('agent_message','reasoning') for t in receipt['item_types'])
        for r in json.loads(f.read_text()):
            assert r['id'] not in seen;seen.add(r['id'])
            out.append(dict(reader=model,**r,raw_sha256=sha256(f.read_bytes()).hexdigest()))
    assert seen==ids and len(ids)==144
(here/'sealed.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
