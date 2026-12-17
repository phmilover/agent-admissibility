"""Combine independently frozen topic labels with mode only after blind consensus."""
import argparse
from collections import Counter
import json
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent


def read(path):
    return [json.loads(l) for l in path.open()]


def join(archive,native):
    scored=json.loads(native.read_text())['rows']
    origins=json.loads((archive/'origins.json').read_text())
    labels={r['audit_id']:r for r in read(archive/'consensus.jsonl')}
    blind={r['audit_id']:r for r in read(archive/'blind.jsonl')}
    assert origins.keys()==labels.keys()==blind.keys()
    total=Counter(r['mode'] for r in scored)
    expected={(r['id'],r['mode']) for r in scored if r['actual'] is not None}
    cases=[];seen=set()
    for aid,links in origins.items():
        for link in links:
            k=(link['id'],link['mode'])
            assert k not in seen
            seen.add(k)
            cases.append(dict(**link,**labels[aid],topic=blind[aid]['topic']))
    assert seen==expected
    summary={}
    for mode,n in total.items():
        group=[r for r in cases if r['mode']==mode]
        summary[mode]=dict(histories=n,valid=len(group),excluded=n-len(group),
                          categories=dict(Counter(r['label'] for r in group)),ambiguous=sum(r['ambiguity'] for r in group))
    meta=json.loads((archive/'provenance.json').read_text())
    report=dict(summary=summary,unique=meta['unique'],independently_disagreed=meta['disagreements'],
                estimated_usd=sum(r['usd'] for r in meta['receipts']),models=sorted({m for b in meta['receipts'] for m in b['model']}),
                blinded_input_sha256=meta['blind_sha256'],consensus_sha256=sha256((archive/'consensus.jsonl').read_bytes()).hexdigest(),
                public_metrics_sha256=sha256(native.read_bytes()).hexdigest(),cases=cases)
    (HERE/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path);p.add_argument('native',type=Path)
    opt=p.parse_args();join(opt.archive,opt.native)
