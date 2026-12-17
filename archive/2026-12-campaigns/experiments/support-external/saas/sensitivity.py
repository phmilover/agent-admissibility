"""Preserve disagreements in evaluation by showing agreement with each and either reader."""
import argparse
from collections import Counter
import json
from pathlib import Path
from agreement import read_labels


def evaluate(raw, left, right):
    output={}
    if {(r['id'],r['mode']) for r in raw}!={(k,m) for k in left for m in 'AB'} or len(raw)!=2*len(left):
        raise ValueError('incomplete paired model records')
    for mode in 'AB':
        for field in ('resolution','handoff'):
            c=Counter()
            for r in raw:
                if r['mode']!=mode:continue
                k=r['id'];value=(r.get('prediction') or {}).get(field)
                a,b=left[k][field], right[k][field]
                c['n']+=1;c['matches_A_reader']+=int(value==a);c['matches_B_reader']+=int(value==b)
                c['matches_both']+=int(value==a==b)
                c['matches_either']+=int(value==a or value==b)
                if a!=b:
                    c['disputed_n']+=1;c['disputed_matches_A']+=int(value==a);c['disputed_matches_B']+=int(value==b)
                    c['disputed_matches_neither']+=int(value!=a and value!=b)
            output[mode+'/'+field]=c
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('native',type=Path);p.add_argument('archive',type=Path);o=p.parse_args()
    transcripts={r['id']:r['turns'] for r in map(json.loads,(o.archive/'transcripts.jsonl').open())}
    left,right=[read_labels(o.archive,x,transcripts) for x in 'AB']
    print(json.dumps(evaluate(list(map(json.loads,o.native.open())),left,right),indent=2))
