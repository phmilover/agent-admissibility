"""Reconcile external annotations only after blind judgements have been saved."""
from collections import Counter
import json
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent


def read(path):
    rows=[json.loads(line) for line in path.open()]
    out={r['id']:r for r in rows}
    assert len(out)==len(rows)
    return out


if __name__=='__main__':
    source=HERE.parent/'cases.jsonl'
    key=read(HERE.parent/'key.jsonl')
    review=read(HERE/'reviewer-gold.jsonl')
    assert review.keys()==key.keys() and len(key)==64
    meta=json.loads((HERE/'provenance.json').read_text())
    assert meta['input_sha256']==sha256(source.read_bytes()).hexdigest()
    tally=Counter()
    disputes=[]
    for k,g in key.items():
        labels=review[k]
        discrepancies={}
        for field in ('resolved','escalate','resolved_turn','escalate_turn'):
            expected=g['expected'][field] if field in g['expected'] else g[field]
            if expected==labels[field]: tally[field]+=1
            else: discrepancies[field]=dict(authored=expected,reviewer=labels[field])
        if labels['ambiguity'].strip() or discrepancies:
            disputes.append(dict(id=k,ambiguity=labels['ambiguity'],disagreements=discrepancies))
    result=dict(n=len(key),agree=dict(tally),complete_unambiguous=len(key)-len(disputes),needs_review=disputes)
    (HERE/'agreement.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))
