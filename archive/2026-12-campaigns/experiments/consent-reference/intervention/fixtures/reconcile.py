"""Audit agreement, preserve all disagreements and fluency objections separately."""
from collections import Counter
import json
from pathlib import Path
import sys
here=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent
out=Path(sys.argv[1])
keys={r['id']:r for r in map(json.loads,(here/'local-key.jsonl').read_text().splitlines())}
reviews={}
models=sys.argv[3:] or ['opus','sonnet']
assert len(models)==2
for model in models:
    raw=[r for p in sorted(out.glob(model+'-??.json')) for r in json.loads(p.read_text())]
    reviews[model]={r['id']:r for r in raw}
    assert len(raw)==len(reviews[model])==len(keys)==240 and reviews[model].keys()==keys.keys()
issues=[]; counts=Counter(); paired=Counter()
for i,k in keys.items():
    language=[]; verified=True
    for model,rs in reviews.items():
        r=rs[i]; mismatches=[f for f in ('object','answer','product_state') if r[f]!=k[f]]
        counts[(model,r['language'])]+=1
        counts[(model,'semantic_match')]+=not mismatches
        language.append(r['language'])
        if mismatches or r['language']!='natural':
            issues.append(dict(id=i,reader=model,disagreements=mismatches,**{f:r[f] for f in ('object','answer','product_state','language','reason')}))
        verified &= not mismatches and r['language']!='misleading'
    paired[('both_semantic_and_nonmisleading',verified)]+=1
    paired[('both_natural',language==['natural','natural'])]+=1
(here/'qa-issues.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in issues))
summary=dict(reader_counts=[[*k,v] for k,v in sorted(counts.items())],paired=[[*k,v] for k,v in sorted(paired.items())])
(here/'qa-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
