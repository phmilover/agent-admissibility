"""Align blind double reading and compare author metadata only after both passes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from review import CATEGORIES, validate


def read_labels(root, tag, transcripts):
    out={}
    for path in sorted((root/'review'/tag).glob('*.audited.json')):
        batch=json.loads(path.read_text())
        validate(batch,[dict(id=r['id'],turns=transcripts[r['id']]) for r in batch])
        for r in batch:
            if r['id'] in out: raise ValueError('duplicate label')
            out[r['id']]=r
    if set(out)!=set(transcripts):raise ValueError('incomplete reading')
    return out


def run(root):
    transcripts={r['id']:r['turns'] for r in map(json.loads,(root/'transcripts.jsonl').open())}
    maps=json.loads((root/'id-map.json').read_text())
    meta={r['id']:r['response']['metadata'] for r in map(json.loads,(root/'source.jsonl').open())}
    left,right=[read_labels(root,t,transcripts) for t in ('A','B')]
    fields={}; consensus=[]
    for f,(_,silent,_) in CATEGORIES.items():
        counts=Counter(); matrix=defaultdict(Counter); classes=Counter()
        for k,r in left.items():
            a,b=r[f],right[k][f];matrix[a][b]+=1
            if a!=b:continue
            counts['same_class']+=1;classes[a]+=1
            if a not in silent:
                counts['agreed_citable']+=1
                if r[f+'_turn']==right[k][f+'_turn']:counts['same_cited_turn']+=1
        fields[f]=dict(counts=counts,agreed_classes=classes,reviewer_matrix=matrix)
    cross=defaultdict(Counter)
    resolution_cross=defaultdict(Counter)
    for k in sorted(transcripts):
        row=dict(id=k)
        for f,(_,silent,_) in CATEGORIES.items():
            a,b=left[k],right[k]
            label=a[f] if a[f]==b[f] else None
            source=(a[f+'_turn'] if label is not None and label not in silent and a[f+'_turn']==b[f+'_turn'] else None)
            row[f]=label;row[f+'_turn']=source
        orig=meta[maps[k]]
        cross[str(orig['escalation_needed'])][row['handoff'] or 'disagreed']+=1
        resolution_cross[orig['resolution_status']][row['resolution'] or 'disagreed']+=1
        consensus.append(row)
    receipts=[json.loads(path.read_text()) for path in (root/'review').glob('*/receipts/*.json')]
    fixes=[json.loads(path.read_text()) for path in (root/'review').glob('*/*.alignment.json')]
    return dict(n=len(transcripts),fields=fields,metadata_escalation_vs_customer_handoff=cross,
                metadata_resolution_vs_customer_report=resolution_cross,
                model_names=sorted({m for r in receipts for m in r['modelUsage']}),
                receipts=len(receipts),receipt_cost_usd=sum(r['total_cost_usd'] or 0 for r in receipts),
                aligned_quote_indices=sum(len(r['fixes']) for r in fixes)),consensus


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('dest',type=Path)
    opt=p.parse_args()
    result,key=run(opt.archive)
    opt.dest.mkdir(parents=True,exist_ok=True)
    (opt.dest/'agreement.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (opt.dest/'consensus.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in key))
