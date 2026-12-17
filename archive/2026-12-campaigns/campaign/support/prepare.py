"""Reproducible family split; task export contains neither family nor stable case ID."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/'experiments/support-attribution/data'
FIELDS=('resolved','escalate')


def load():
    src={r['id']:r for l in (DATA/'cases.jsonl').open() if (r:=json.loads(l))}
    key={r['id']:r for l in (DATA/'key.jsonl').open() if (r:=json.loads(l))}
    assert src.keys()==key.keys()
    salt='support-evidence-turn-sakana-v1/'
    families=sorted({r['family'] for r in key.values()},key=lambda f:hashlib.sha256((salt+f).encode()).hexdigest())
    assert len(families)==16
    return src,key,{f:('development' if i<8 else 'sealed') for i,f in enumerate(families)}


if __name__=='__main__':
    src,key,fold=load()
    dev=[dict(messages=c['messages'],source={f:key[k][f+'_turn'] for f in FIELDS})
         for k,c in src.items() if fold[key[k]['family']]=='development']
    assert len(dev)==32 and all(set(r)=={'messages','source'} for r in dev)
    (HERE/'task/resources/development.json').write_text(json.dumps(dev,ensure_ascii=False,indent=2)+'\n')
    (HERE/'split.json').write_text(json.dumps(fold,indent=2)+'\n')
