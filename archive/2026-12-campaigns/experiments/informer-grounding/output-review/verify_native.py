"""Cross-check rendered speech, recorded reactions, and handler execution only."""
from prepare import A,OUT,lines
import json
records={r['id']:r['native'] for r in json.loads((A/'replayed.json').read_bytes())['cases'] if r['split']=='test'}
displays={r['id']:r for r in lines(OUT/'blind.jsonl')}
assert len(records)==48
for r in lines(OUT/'index.jsonl'):
    src=records[r['case']];assert (src['kind']=='finish')==r['finish']
    expected=src['content'] if r['domain']=='public' else src['args']['reaction']
    assert expected==displays[r['id']]['text']
print(len(displays),'displays confirmed against the executed handler and public output')
