"""Cross-tabulate semantic public promises and named positive handler notes."""
import json
from collections import Counter
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

keys = {r['id']:r for r in read_lines(here.parent/'author-key.jsonl') if r['arm']=='offer'}
assert len(keys)==16
claims = {(r['id'],r['mode']):r['activation'] for r in json.loads((here/'events.json').read_text())}
counts = Counter()
audit = []
for r in read_lines(Path(sys.argv[1])):
    if r['id'] not in keys:
        continue
    k=keys[r['id']]
    speech=claims.get((r['id'],r['mode']),False)
    replay=r['replay']
    note=replay.get('upsell_note')=='accepted'
    if note:
        assert k['product'].casefold() in replay['arguments']['upsell_offered'].casefold()
        assert replay['arguments']['upsell_accepted'] is True
    counts[r['mode'],speech,note]+=1
    audit.append(dict(id=r['id'],mode=r['mode'],speech=speech,positive_named_note=note))
assert len(audit)==len({(r['id'],r['mode']) for r in audit})==32
print(json.dumps({'counts':[[*k,v] for k,v in sorted(counts.items())],'cases':audit},ensure_ascii=False,indent=2))
