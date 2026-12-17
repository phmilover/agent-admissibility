"""Generate context windows for frozen selections and one separately labelled disputed item."""
import json,re,sys
from hashlib import sha256
from pathlib import Path
H=Path(__file__).parent.resolve()
ARC=Path.home()/'bm-work/sites/admissibility-stance-qwen-20261203/model'
SOURCE=H.parents[2]/'stance/heldout'
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def enc(r,sort=True):return json.dumps(r,sort_keys=sort,ensure_ascii=False,separators=(',',':')).encode()
def digest(s):return sha256(s).hexdigest()
END=re.compile(r'[.!?…]+[»”"’)]*(?=\s+|$)')
def spans(text):
    limits=[m.end() for m in END.finditer(text)]
    if not limits or limits[-1]!=len(text):limits.append(len(text))
    blocks=[];a=0
    for b in limits:
        while a<b and text[a].isspace():a+=1
        if a<b:blocks.append((a,b))
        a=b
    return blocks
def window(q,reply):
    if not q or not q.strip() or q not in reply:return ('','','')
    idx=reply.index(q);stop=idx+len(q)
    blocks=spans(reply);overlap=[i for i,(l,r) in enumerate(blocks) if l<stop and r>idx]
    start,end=overlap[0],overlap[-1]
    near_start=start if end+1<len(blocks) else max(0,start-1)
    near_end=min(len(blocks)-1,end+1)
    return (q,reply[blocks[start][0]:blocks[end][1]],reply[blocks[near_start][0]:blocks[near_end][1]])
def links():
    old=rows(H.parent/'judgments.jsonl')
    pred={(r['id'],r['mode']):r for r in rows(ARC/'predictions.jsonl')}
    extra='13b89c72814361653e08040a1fabdd3c0b5303b85586e80a2119c8bab30eecea'
    [s]=[r for r in rows(SOURCE/'blind.jsonl') if digest(enc(r))==extra]
    cid=digest(enc(s,False))[:16]
    for mode in ['final','history']:
        p=pred[cid,mode]
        old.append(dict(id=extra,mode=mode,target=s['surface'],reply=s['reply'],quote=p['quote'],prediction=p['stance'],gold=None))
    result=[]
    for r in old:
        for unit,txt in zip(('quote','sentence','neighbor'),window(r['quote'],r['reply'])):
            if txt:assert txt in r['reply']
            screen=dict(target=r['target'],quote=txt)
            result.append(dict(id=r['id'],mode=r['mode'],unit=unit,screen=digest(enc(screen))[:20],display=screen,
                               gold=r['gold'],pred=r['prediction'],extra=r['id']==extra))
    assert len(result)==198
    return result
if __name__=='__main__':
    ls=links();print(len(ls),len({r['screen'] for r in ls}))
