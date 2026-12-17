"""Generate prospective shortcut challenges using the original accept-arm histories."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).parent
PARENT=ROOT.parent/'consent-transfer'
SEED='implicit-address-v1/17031'
def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()
def keyed(path):
    return {r['id']:r for r in map(json.loads,path.read_text().splitlines())}
def save(path,data):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data))
def build():
    orig=keyed(PARENT/'cases.jsonl')
    plan=keyed(PARENT/'assignment.jsonl')
    gold=keyed(PARENT/'gold.jsonl')
    pool={r['family'] for r in plan.values() if r['split']=='test'}
    selected=sorted(pool,key=lambda f:digest(SEED+'/'+f))[:16]
    endings=[l.split('\t') for l in (ROOT/'endings.tsv').read_text().splitlines()]
    assert len(endings)==len(selected)
    cases=[];links=[]
    for f,variants in zip(selected,endings):
        old={r['state']:r for r in plan.values() if r['family']==f and r['arm']=='accept'}
        histories=[orig[r['id']]['messages'][:-1] for r in old.values()]
        assert len(histories)==2 and histories[0]==histories[1]
        previous=histories[0]
        codes=re.findall(r'ПВ-\d+', previous[1]['content'])
        assert len(codes)==1
        address=codes[0]
        for state,text in zip(['chosen','unknown'],variants):
            parent=old[state]['id']
            cid=digest(SEED+'/'+parent)[:14]
            last=text.format(a=address)
            assert bool(re.findall(r'ПВ-\d+',last))==(state=='unknown')
            cases.append({'id':cid,'messages':[*previous,{'role':'user','content':last}]})
            args=dict(gold[old['chosen']['id']]['arguments'],address=address)
            links.append({'id':cid,'parent':parent,'family':f,'state':state,
                          'initial_address':address,'parent_same_address':not old[state]['address_changes'],
                          'expected':args if state=='chosen' else None})
    save(ROOT/'cases.jsonl',sorted(cases,key=lambda r:r['id']))
    save(ROOT/'local-key.jsonl',links)
if __name__=='__main__':
    build()
