"""Reproduce the frozen policy on a separate local release of native calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from prepare import HERE,collect
sys.path.insert(0,str(HERE/'task'))
from evaluate import score


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frozen-dir', type=Path, default=HERE/'frozen')
    args=parser.parse_args()
    assumed=json.loads((args.frozen_dir/'manifest.json').read_text())
    program=args.frozen_dir/'program.py'
    assert hashlib.sha256(program.read_bytes()).hexdigest()==assumed['sha256']
    rows,families=collect(args.run,{'test'})
    assert len(rows)==38 and len(families)==6
    m,hold=score(program,rows)
    details=[dict(**r,hold=h) for r,h in zip(rows,hold)]
    by_outcome={g:dict(Counter('hold' if r['hold'] else 'allow' for r in details if r['outcome']==g))
                for g in sorted(set(r['outcome'] for r in rows))}
    args.output.write_text(json.dumps(dict(metrics=m,by_outcome=by_outcome,cases=details),indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main()
