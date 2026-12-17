"""Summarize only the supplementary reader; do not read model scores."""
import argparse
from collections import Counter
import json
from pathlib import Path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    gold={r['id']:r for r in json.loads((a.archive/'local.json').read_text())}
    seen=set();counts=Counter();decisions=[]
    for f in sorted(a.archive.glob('*-*.json')):
        for r in json.loads(f.read_text()):
            i=r['id'];assert i not in seen;seen.add(i);k=gold[i]
            outcome='expected' if r['judgment']==k['expected'] else 'opposite' if r['judgment'] in ('A','B') else r['judgment']
            counts[k['condition']+'/'+k['field']+'/'+outcome]+=1
            decisions.append(dict(**k,judgment=r['judgment'],outcome=outcome,reason=r['reason']))
    assert seen==set(gold) and len(seen)==128
    receipts=[json.loads(f.read_text()) for f in a.archive.glob('*.receipt')]
    summary=dict(unique_target_texts=64,judgments=128,counts=counts,receipts=len(receipts),
                 readers=sorted({m for r in receipts for m in r['modelUsage']}),
                 receipt_usd=sum(r['total_cost_usd'] or 0 for r in receipts))
    (a.out/'reader-metrics.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    (a.out/'judgments.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in decisions))
