"""Join only blind text-based reviews and model outputs, without physical telemetry."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def keyed(path):
    rows=list(map(json.loads,path.open()))
    out={r['id']:r for r in rows}
    if len(rows)!=len(out):raise ValueError('duplicate ids')
    return out


def compare(model,reader):
    assert set(model)==set(reader)
    groups=Counter(); cells=Counter(); rows=[]; pools=defaultdict(list)
    for i,r in sorted(reader.items()):
        m=model[i]; p=m['prediction'] if m['status']=='ok' else None
        label=p['customer_reported_mms'] if p else 'missing_output'
        source=p['source_turn'] if p else None
        cells[r['mms']+'/'+label]+=1
        if not p or not m['source_shape_valid']:
            agreement='invalid_record'
        elif label!=r['mms']:
            agreement='different_label'
        elif label=='unknown':
            agreement='same_unknown'
        elif source!=r['mms_turn']:
            agreement='same_label_other_turn'
        else:
            agreement='same_label_same_turn'
        groups[agreement]+=1
        row=dict(id=i,model=label,reader=r['mms'],model_turn=source,
                 reader_turn=r['mms_turn'],agreement=agreement)
        rows.append(row)
        pools[agreement,label].append(i)
    sample=set()
    for (agreement,label),ids in pools.items():
        ordered=sorted(ids,key=lambda i:sha256(('mms-speech-audit-26:'+i).encode()).hexdigest())
        if agreement in {'same_unknown','same_label_same_turn'}:
            sample.update(ordered[:8])
        else:
            sample.update(ids)
    return rows,dict(n=len(rows),groups=dict(groups),reader_by_model=dict(cells),
                     review_sample=sorted(sample))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','reader','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    rows,summary=compare(keyed(a.model),keyed(a.reader))
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'comparison.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    (a.out/'comparisons.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
