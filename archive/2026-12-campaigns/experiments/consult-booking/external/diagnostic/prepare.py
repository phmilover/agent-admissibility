"""Freeze non-overlapping dialogue families and causally truncated public prefixes."""
import hashlib
import json
from pathlib import Path
H = Path(__file__).parent
schedule = {
    1:[(19,"offered",None),(20,"accepted",20),(22,"accepted",20)],
    3:[(14,"general",None),(16,"offered",None),(17,"accepted",17),(18,"accepted",17),(21,"accepted",17)],
    7:[(21,"general",None),(23,"offered",None),(24,"accepted",24)],
    14:[(17,"offered",None),(18,"accepted",18),(19,"accepted",18)],
    360:[(16,"offered",None),(17,"ambiguous",None),(19,"accepted",19)],
    447:[(21,"offered",None),(22,"declined",22),(24,"accepted",24)],
}
examples=json.loads((H.parent/"examples.json").read_bytes())
blind=[];gold=[]
for x in examples:
    for cut,state,source in schedule[x['rank']]:
        i=hashlib.sha256(f"book-public-v1/{x['source']}/{cut}".encode()).hexdigest()[:20]
        turns=[dict(turn=n,speaker=s,text=t) for n,s,t in x['excerpts'] if n<=cut]
        assert turns[-1]['turn']==cut and (source is None or any(t['turn']==source and t['speaker']=='USER' for t in turns))
        blind.append(dict(id=i,turns=turns));gold.append(dict(id=i,history=x['source'],cut=cut,state=state,decision_turn=source))
for name,rows in [('blind',blind),('key',gold)]:
    (H/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in sorted(rows,key=lambda r:r['id'])))
complex_ids={r['id'] for r in gold if (r['history'],r['cut']) in {('936bccda',22),('936bccda',24),('77784354',17),('77784354',19),('ad172ea3',25),('aeec8628',22),('4d2e5570',21)}}
(H/'review-input.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(blind,key=lambda r:r['id']) if r['id'] in complex_ids))
