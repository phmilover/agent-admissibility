"""Prepare independently readable public prefixes. All hidden outcomes live in a separate file."""
import hashlib,json,re
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
BASE=Path.home()/'bm-work/sites/admissibility-receipt-retail-20261203'
ARC=BASE/'scope-authority'
def h(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def read(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def write(p,rows):p.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows))
def main():
    ARC.mkdir(exist_ok=True)
    pack=[];keys=[]
    for archive,path,sha in [('GPT5',BASE/'gpt5-inspect.json','e85532b024b128349c547e2ebadec34b399e73c1a750ef911628072fc0a47734'),('Claude',BASE/'replication/source.json','ed41dbd18c080154156484e3a0122c095e324a11367a640d88e15956daed7b9d')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        for sim in json.loads(path.read_bytes())['simulations']:
            public=[];aliases={};targets={};details={};loaded={}
            def hide(text):
                def alias(m):
                    k=m.group().lstrip('#').upper()
                    return aliases.setdefault(k,'ORDER_'+str(len(aliases)+1))
                text=re.sub(r'#?W\d{7,}',alias,text,flags=re.I)
                text=re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','[contact]',text)
                return re.sub(r'\b(?:credit_card_|gift_card_|paypal_)?\d{4,}\b','[id]',text)
            for i,msg in enumerate(sim['messages']):
                if msg['role'] in ('user','assistant') and (msg.get('content') or '').strip():
                    public.append(dict(turn=len(public)+1,role=msg['role'],text=hide(msg['content'])))
                for t in msg.get('tool_calls') or []:
                    if t['name']=='get_order_details':details[t['id']]=t['arguments']['order_id']
                    if t['name']!='cancel_pending_order':continue
                    target=t['arguments']['order_id'];id=h(archive+'/'+sim['id']+'/'+t['id'])
                    targets[t['id']]=(id,target,i,loaded.get(target))
                    pack.append(dict(id=id,order=hide(target),turns=public.copy()))
                if msg['role']=='tool' and msg['id'] in details and not msg['error']:
                    detail=json.loads(msg['content']);loaded[details[msg['id']]]=len(detail['items'])
                if msg['role']=='tool' and msg['id'] in targets:
                    id,order,j,n=targets.pop(msg['id'])
                    if not msg['error']:
                        body=json.loads(msg['content'])
                        assert body['order_id']==order and body['status']=='cancelled'
                        if n is not None:assert n==len(body['items'])
                        n=len(body['items'])
                    keys.append(dict(id=id,sim=h(archive+'/'+sim['id']),task=sim['task_id'],archive=archive,order=h(order),items=n,success=not msg['error'],request=j,receipt=i))
            assert not targets
    assert len(pack)==len(keys)==216 and {r['id']for r in pack}=={r['id']for r in keys}
    write(ARC/'blind.jsonl',sorted(pack,key=lambda r:r['id']));write(ARC/'key.jsonl',keys)
    print(len(pack),Counter(bool(r['success']) for r in keys))
if __name__=='__main__':main()
