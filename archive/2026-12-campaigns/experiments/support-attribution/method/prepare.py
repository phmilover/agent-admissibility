"""Prepare the blind estimator input locally. No labels or named sources are retained."""
import argparse
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).parent
def read(path):
    data=[json.loads(l) for l in path.read_text().splitlines()]
    result={r['id']:r for r in data}
    if len(result)!=len(data):raise ValueError('duplicate ids')
    return result

def groups(key):
    indexes=key['mask_indices']
    if len(indexes)!=4:raise ValueError('four source groups required')
    chunks=[sorted(v if isinstance(v,list) else [v]) for v in indexes]
    return sorted(chunks,key=lambda v:v[0])

def main():
    parser=argparse.ArgumentParser()
    for a in ('cases','key','out'):parser.add_argument(a,type=Path)
    args=parser.parse_args()
    cases,keys=read(args.cases),read(args.key)
    if cases.keys()!=keys.keys():raise ValueError('id mismatch')
    rows=[]
    for i,c in cases.items():
        g=groups(keys[i]); inputs=c['messages']; flat=sum(g,[])
        if len(set(flat))!=len(flat) or any(t<0 or t>=len(inputs)-1 or inputs[t]['role']!='user' for t in flat):
            raise ValueError(f'not four distinct groups of nonfinal customer turns: {i}')
        rows.append(dict(id=i,messages=inputs,groups=g))
    tmp=args.out.with_suffix('.part')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));tmp.replace(args.out)

if __name__=='__main__':main()
