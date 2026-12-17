"""Integrity check for the 13 selected turns, without redistributing dialogue text."""
from collections import Counter
import csv,hashlib,json,sys
from pathlib import Path
here=Path(__file__).parent
sys.path.insert(0,str(here.parent))
from screen import screen
data=Path(sys.argv[1])
labels=list(csv.DictReader((here/'turns.tsv').open(),delimiter='\t'))
totals=Counter();found=set()
for domain in ('banking','finance'):
    result=screen((data/(domain+'.jsonl')).read_bytes())
    original=json.loads((here.parent/'inventory.json').read_text())[domain]
    assert original==result
    totals.update(result['counts'])
    found.update((domain,r['dialogue'],r['turn']) for r in result['selected'] if set(r['tags'])&{'first_person_pay_with_time','reschedule_with_payment'})
assert len(found)==len(labels)==13 and found=={(r['domain'],r['id'],int(r['turn'])) for r in labels}
summary={'screen':dict(totals),'classes':dict(Counter(r['class'] for r in labels)),'reschedule':dict(Counter(r['reschedule'] for r in labels))}
(here/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
