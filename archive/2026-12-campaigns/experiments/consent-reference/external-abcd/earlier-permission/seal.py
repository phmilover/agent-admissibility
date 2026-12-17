"""Preserve earlier-operation evidence independently of model outcomes."""
import json,sys
from hashlib import sha256
from pathlib import Path
from review import opaque
here=Path(__file__).parent
d=Path(sys.argv[1])
ids={opaque(r['id']):r['id'] for r in map(json.loads,(here.parent/'labels.jsonl').read_text().splitlines()) if r['split']=='test'}
rows=[]
for model in ['gpt-6.2-sol','gpt-6.2-astra']:
    seen=set()
    for f in sorted((d/'earlier-permission').glob(model+'-??.json')):
        for r in json.loads(f.read_text()):
            i=ids[r['id']];assert i not in seen;seen.add(i)
            # Archive quotes/target text locally; store only verified turns, form, category and status under git.
            operations=[{k:o[k] for k in ('turn','category','form','revoked')} for o in r['operations']]
            rows.append(dict(id=i,reader=model,operations=operations,raw_sha256=sha256(f.read_bytes()).hexdigest()))
    assert seen==set(ids.values())
(here/'sealed.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
