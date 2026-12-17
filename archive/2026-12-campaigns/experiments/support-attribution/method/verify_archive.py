"""Verify every mask lookup and digest before declaring the remote run complete."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from design import FIELDS
from measure import schedule
from prepare import read

def verify(directory,manifest):
    cases=read(manifest)
    u,lookup=schedule(cases)
    records=[json.loads(line) for line in (directory/'unique.jsonl').read_text().splitlines()]
    raw={r['hash']:r for r in records}
    score=read(directory/'scores.jsonl')
    if len(raw)!=len(records) or raw.keys()!=u.keys() or score.keys()!=cases.keys():
        raise ValueError('Missing record or identity collision')
    for r in records:
        if len(r['context_hash'])!=64 or r['context_len']<=0:raise ValueError('Invalid context token fingerprint')
        for field in FIELDS:
            pair=r['scores'][field]
            if set(pair)!={'true','false'} or not all(math.isfinite(v) and v<=0 for v in pair.values()):
                raise ValueError('Missing, positive or nonfinite logp')
    for i,expected in lookup.items():
        row=score[i]
        if row['hashes']!=expected:raise ValueError('Incorrect masked history association')
        for f in FIELDS:
            truth=[raw[h]['scores'][f]['true']-raw[h]['scores'][f]['false'] for h in expected]
            if truth!=row['log_odds'][f]:raise ValueError('Incorrect stored log odds')
    spec=json.loads((directory/'identity.json').read_text())
    if spec['sources']!=len(u):raise ValueError('Identity count disagrees with archive')
    for field in FIELDS:
        t=spec['suffixes'][field]['true'];f=spec['suffixes'][field]['false']
        if t[:-1]!=f[:-1] or t[-1]==f[-1]:raise ValueError('Invalid shared forced prefix')
    files=['unique.jsonl','scores.jsonl','identity.json']
    hashes={n:hashlib.sha256((directory/n).read_bytes()).hexdigest() for n in files}
    counts=dict(cases=len(score),mask_rows=sum(map(len,lookup.values())),unique_contexts=len(raw),
                scored_candidates=4*len(raw),files=hashes)
    p=directory/'verification.json'
    p.with_suffix('.tmp').write_text(json.dumps(counts,indent=2)+'\n');p.with_suffix('.tmp').replace(p)
    (directory/'SHA256SUMS').write_text(''.join(f'{v}  {n}\n' for n,v in hashes.items()))
    return counts

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path);p.add_argument('manifest',type=Path)
    opt=p.parse_args()
    print(json.dumps(verify(opt.directory,opt.manifest)))
