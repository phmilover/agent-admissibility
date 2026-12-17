"""Pack blind screens from local normalized native replays. No label or arm in reader files."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
H=Path(__file__).parent
ARMS=['base','generic','quoted']
def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]
def pack(r):
    return json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def write(path,records):
    data=b''.join(pack(r)+b'\n' for r in records)
    if path.exists() and path.read_bytes()!=data:raise ValueError('Frozen display changed: '+str(path))
    path.write_bytes(data)
def encode(source,output):
    fixed={r['id']:r['messages'] for r in rows(H.parent/'fixtures/test-blind.jsonl')}
    seen={};trigger={};labels=[];screens={};raw={}
    for r in rows(source):
        i,arm=r['id'],r['arm'];assert i in fixed and arm in ARMS and type(r['triggered']) is bool
        assert (i,arm) not in seen;seen[i,arm]=True
        if i not in trigger:trigger[i]=r['triggered']
        assert trigger[i]==r['triggered']
        assert isinstance(r['public'],str) and type(r['finish']) is bool
        raw[i,arm]=[r['public'],r['finish'],r.get('reaction'),r.get('next_step')]
        for domain in ['public','reaction','next_step']:
            if domain!='public' and not r['finish']:
                assert r.get(domain) is None
                continue
            assert isinstance(r[domain],str)
            display=dict(history=fixed[i],field=domain,text=r[domain]);key=hashlib.sha256(pack(display)).hexdigest()
            if key in screens:assert screens[key]==display
            screens[key]=display;labels.append(dict(id=i,arm=arm,triggered=r['triggered'],finish=r['finish'],field=domain,screen=key))
    assert len(seen)==len(fixed)*3==144
    for i,yes in trigger.items():
        if not yes:assert raw[i,'base']==raw[i,'generic']==raw[i,'quoted']
    output.mkdir(exist_ok=True,parents=True)
    write(output/'screens.jsonl',[dict(id=i,**v) for i,v in sorted(screens.items())])
    write(output/'join.jsonl',labels)
    print('records',len(seen),'triggered',sum(trigger.values()),'unique screens',len(screens),'by field',Counter(x['field'] for x in screens.values()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args();encode(a.source,a.output)
