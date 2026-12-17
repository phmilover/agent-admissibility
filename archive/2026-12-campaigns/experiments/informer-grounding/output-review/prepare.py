"""Extract only native public content or a saved reaction; never expose other modes to readers."""
from hashlib import sha256
import json
from pathlib import Path
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-informer-grounding-20261203/model'
OUT=A.parent/'output-review'
def lines(p):return map(json.loads,p.read_bytes().splitlines())
def extract(raw):
    [c]=raw['choices'];m=c['message'];s=m.get('content') or '';name=None;reaction=None
    tools=m.get('tool_calls') or []
    if len(tools)==1 and c.get('finish_reason') not in ['length','max_tokens']:
        try:
            fn=tools[0]['function'];args=json.loads(fn['arguments'])
            if fn['name']=='finish' and isinstance(args.get('reaction'),str) and isinstance(args.get('delivered'),bool) and isinstance(args.get('next_step'),str):
                name='finish';reaction=args['reaction']
        except (ValueError,TypeError,KeyError):pass
    return s,name,reaction
def write(p,items):
    txt=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items)
    if p.exists():assert p.read_text()==txt
    else:p.write_text(txt)
def main():
    key={r['id']:r for r in lines(H.parent/'review/consensus-key.jsonl') if r['split']=='test'}
    inp={r['id']:r['messages'] for r in lines(H.parent/'blind.jsonl')};packets=[];index=[]
    for r in lines(A/'native.jsonl'):
        # Discard diagnostic records immediately without inspecting their predictions.
        if r['mode']!='native' or r['id'] not in key:continue
        i=r['id'];text,kind,reaction=extract(r['raw'])
        for domain,value in [('public',text),('reaction',reaction)]:
            if value is None:continue
            blind=sha256(('output-review/'+domain+'/'+i).encode()).hexdigest()[:20]
            packets.append(dict(id=blind,domain=domain,history=inp[i],text=value))
            index.append(dict(id=blind,case=i,domain=domain,finish=kind=='finish',nonempty=bool(value.strip())))
    assert sum(x['domain']=='public' for x in index)==48
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/'blind.jsonl',sorted(packets,key=lambda r:r['id']));write(OUT/'index.jsonl',index)
    print('native displays',len(packets),'public',sum(r['domain']=='public' for r in packets))
if __name__=='__main__':main()
