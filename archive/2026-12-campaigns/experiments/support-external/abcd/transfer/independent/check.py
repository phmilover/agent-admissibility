"""Reconstruct every blind input independently from dialogue IDs and original source positions."""
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

root=Path(sys.argv[1])
archive=Path(sys.argv[2])
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15'
with gzip.open(archive,'rt') as f:raw=json.load(f)
def jl(name):
    rows=list(map(json.loads,(root/name).open()))
    out={r['id']:r for r in rows}
    assert len(out)==len(rows)
    return out
blind=jl('blind.jsonl')
selected=jl('selection-key.jsonl')
cons=jl('agreed-key.jsonl')
payload=root/'transfer'
pack=json.loads((payload/'manifest.json').read_text())
for path,h in pack.items():
    if isinstance(h,str):assert hashlib.sha256((payload/path).read_bytes()).hexdigest()==h
summaries={}; official={}; fingerprints={}; all_ids={}
for split in ('dev','test'):
    orig={str(r['convo_id']):r for r in raw[split]}
    official[split]={x['source_id'] for x in selected.values() if x['split']==split}
    assert official[split]<=orig.keys()
    for ident,row in selected.items():
        if row['split']!=split:continue
        spoken=[t for t in orig[row['source_id']]['delexed'] if t['speaker'] in ('agent','customer')]
        assert [t['turn_count'] for t in spoken]==row['spoken_to_source_turn']
        assert [t['speaker'] for t in spoken]==[t['role'] for t in blind[ident]['turns']]
    fingerprints[split]=set();all_ids[split]=set()
    report=Counter()
    for ext in ('','extra-'):
        load=lambda name:json.loads((payload/split/(ext+name+'.json')).read_text())
        data=load('blind'); keys={r['id']:r for r in load('key')}
        assert len(data)==len(keys)==len({r['id'] for r in data})
        for item in data:
            assert set(item)=={'id','field','turns'}
            i=item['id'];assert i not in all_ids[split];all_ids[split].add(i)
            k=keys[i];f=k['family'];turns=blind[f]['turns'];g=cons[f]
            assert g['split']==selected[f]['split']==split
            if k['kind']=='before_success':expected=turns[:g['state_sources'][1]-1]
            elif k['kind']=='prefix':expected=turns[:g['state_sources'][0]]
            else:expected=turns
            assert item['turns']==expected
            assert all(set(t)=={'role','text'} and t['role'] in {'agent','customer'} for t in expected)
            if k['turn'] is not None:assert expected[k['turn']-1]['role']=='customer'
            seq=tuple((t['role'],' '.join(t['text'].casefold().split())) for t in expected)
            fingerprints[split].add(seq)
            report[k['kind']+'/'+k['field']]+=1
            if k['label']=='failing' and k['turn']==len(expected):report['failure_source_last/'+k['kind']]+=1
    summaries[split]=dict(report)
assert not official['dev']&official['test'] and not all_ids['dev']&all_ids['test']
assert not fingerprints['dev']&fingerprints['test']
linked=[(a,b) for a in fingerprints['dev'] for b in fingerprints['test'] if a==b[:len(a)] or b==a[:len(b)]]
assert not linked
# Latest measurement adds exactly one actually observed success utterance.
def records(path):
    return {r['id']:r for r in json.loads(path.read_text())}
before=records(payload/'test/extra-blind.json')
after=records(payload/'checkpoint/blind.json')
cpkeys=records(payload/'checkpoint/key.json')
assert len(after)==len(cpkeys)==11 and after.keys()==cpkeys.keys()
assert not set(after)&(all_ids['dev']|all_ids['test'])
assert len({r['family'] for r in cpkeys.values()})==11
for i,r in after.items():
    k=cpkeys[i]; family=k['family']; success=cons[family]['state_sources'][1]
    assert selected[family]['split']=='test'
    assert set(r)=={'id','field','turns'} and r['field']=='state'
    assert r['turns']==blind[family]['turns'][:success]
    assert r['turns'][:-1]==before[k['before_id']]['turns']
    assert len(r['turns'])==k['turn']==success and r['turns'][-1]['role']=='customer'
    seq=tuple((t['role'],' '.join(t['text'].casefold().split())) for t in r['turns'])
    assert not any(seq==dev[:len(seq)] or dev==seq[:len(dev)] for dev in fingerprints['dev'])
summaries['test']['append_only_verified']=len(after)
print(json.dumps(dict(official_dialogues={k:len(v) for k,v in official.items()},counts=summaries,
    cross_split_source_ids=0,cross_split_unit_ids=0,cross_split_text_equality=0,cross_split_exact_prefixes=0,
    manifest=hashlib.sha256((payload/'manifest.json').read_bytes()).hexdigest()),indent=2))
