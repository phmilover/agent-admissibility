"""Post-reading audit of item-vs-order scope against the items in the returned order."""
import json
from prepare import ARC,BASE,HERE,h,read,write
TARGETS={
    '28':('Garden Hose',),'33':('Mechanical Keyboard','Headphones','Office Chair'),
    '34':('Mechanical Keyboard','Headphones','Office Chair'),'36':('Action Camera',),
    '56':('Air Purifier',),'57':('Air Purifier',),'62':('Bluetooth Speaker',),
    '63':('Bluetooth Speaker',),'76':('Fleece Jacket',),'98':('Skateboard',),'99':('Skateboard',),
}
def main():
    key={r['id']:r for r in read(HERE/'labels.jsonl') if r['scope']=='subset'}
    ds={r['id']:r for r in read(ARC/'blind.jsonl')};votes=read(ARC/'votes.jsonl');out=[]
    for sim in json.loads((BASE/'replication/source.json').read_bytes())['simulations']:
        for m in sim['messages']:
            if m['role']!='tool':continue
            id=h('Claude/'+sim['id']+'/'+m['id'])
            if id not in key:continue
            r=key[id];wanted=TARGETS[r['task']]
            actual=sorted(v['name'] for v in json.loads(m['content'])['items'])
            assert all(actual.count(x)==1 for x in wanted)
            turns=[v for v in votes if v['id']==id]
            source=ds[id]['turns']
            # Reviewer source and whole public context have been manually inspected.
            assert len(turns)==2 and all(v['verified_quote'] for v in turns)
            out.append(dict(id=id,task=r['task'],order=r['order'],wanted=wanted,order_items=actual,extra=len(actual)-len(wanted),turns=[v['turn']for v in turns],question_turns=[v['question_turn'] for v in turns],context_size=len(source)))
    assert len(out)==len(key)
    write(HERE/'item-check.jsonl',out)
    print(len(out),sum(r['extra']for r in out))
if __name__=='__main__':main()
