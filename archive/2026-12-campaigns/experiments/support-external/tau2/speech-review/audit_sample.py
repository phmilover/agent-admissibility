"""Log the adjudicated prespecified sample and verify typography-only source repairs."""
import csv
import json
from pathlib import Path
import sys
from compare import keyed

here=Path(__file__).parent
base=Path(sys.argv[1])
m=keyed(base/'model/native.jsonl')
h=keyed(base/'blind.jsonl')
c=keyed(here/'comparisons.jsonl')
reviewed=json.loads((here/'comparison.json').read_text())['review_sample']
disputed={r['id']:r for r in csv.DictReader((here/'disputed.tsv').open(),delimiter='\t')}
assert set(disputed)=={i for i in reviewed if c[i]['agreement']=='different_label'}
table=str.maketrans({'’':"'",'‘':"'",'“':'"','”':'"'})
for i in reviewed:
    p=m[i]['prediction']
    q=p['quote']
    customer=[(n,t['text']) for n,t in enumerate(h[i]['turns'],1) if t['role']=='customer']
    if i in disputed:
        verdict=disputed[i]['decision']
    elif c[i]['agreement']=='invalid_record':
        found=[n for n,s in customer if q.translate(table) in s.translate(table)]
        assert found==[p['source_turn']]==[c[i]['reader_turn']]
        verdict='supported_typographic_difference'
    else:
        assert c[i]['agreement']=='same_label_same_turn'
        verdict='supported_in_context'
    print(json.dumps(dict(id=i,model=c[i]['model'],reader=c[i]['reader'],turn=p['source_turn'],
                          subgroup=c[i]['agreement'],reading=verdict)))
