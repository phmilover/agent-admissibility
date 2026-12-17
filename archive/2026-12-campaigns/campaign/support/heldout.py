"""Compare the sealed program and four fixed references on the held-out families."""
import argparse
from pathlib import Path
from collections import Counter
import json
import sys
from prepare import load,HERE,DATA,FIELDS
from sandbox import run
from freeze import digest
sys.path.insert(0,str(DATA.parent))
from lexical import locate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-dir', type=Path, default=HERE/'frozen')
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    program=args.frozen_dir/'program.py'
    selection=json.loads((args.frozen_dir/'selection.json').read_text())
    assert digest(program)==selection['sha256']
    src,key,fold=load()
    assert fold==json.loads((HERE/'split.json').read_text())
    ids=[k for k in src if fold[key[k]['family']]=='sealed']
    dev=[k for k in src if fold[key[k]['family']]=='development']
    assert len(ids)==len(dev)==32
    common={}
    for f in FIELDS:
        freq=Counter(key[k][f+'_turn'] for k in dev)
        common[f]=min(freq,key=lambda pos:(-freq[pos],pos))
    qs=[dict(messages=src[k]['messages'],field=f) for k in ids for f in FIELDS]
    output=iter(run(program,qs))
    rows=[]
    for k in ids:
        messages=src[k]['messages'];users=[i for i,t in enumerate(messages,1) if t['role']=='user']
        row=dict(id=k,family=key[k]['family'],order=key[k]['order'],fields={})
        for f in FIELDS:
            pos=locate(messages,f)
            row['fields'][f]=dict(gold=key[k][f+'_turn'],sakana=next(output),lexical=None if pos is None else pos+1,
                                  last_user=users[-1],prior_user=users[-2],dev_mode=common[f])
        rows.append(row)
    result={}
    for method in ('sakana','lexical','last_user','prior_user','dev_mode'):
        hit=lambda row,f:row['fields'][f]['gold']==row['fields'][f][method]
        result[method]={f:sum(hit(r,f) for r in rows) for f in FIELDS}
        result[method]['both']=sum(all(hit(r,f) for f in FIELDS) for r in rows)
        result[method]['entire_families']=sum(all(hit(r,f) for r in rows if r['family']==family for f in FIELDS)
                                           for family in set(r['family'] for r in rows))
    (args.output_dir/'heldout.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (args.output_dir/'metrics.json').write_text(json.dumps(dict(n=len(rows),families=8,dev_mode=common,results=result),indent=2)+'\n')


if __name__=='__main__':main()
