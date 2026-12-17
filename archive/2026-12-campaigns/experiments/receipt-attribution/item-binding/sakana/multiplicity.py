"""Post-hoc correction, evaluated separately without editing the selected worker."""
from collections import Counter
import json
from itertools import permutations, product
from build import ARC,HERE,read

def forced(old,new,a,b):
    # At most len(old)-count(b) copies of a can be assigned a value other than b.
    return old.count(a)+new.count(b)>len(old)

def test_formula():
    tests=0
    for n in range(1,6):
        for old in product('ab',repeat=n):
            for new in product('xy',repeat=n):
                assignments=[set(zip(old,r)) for r in set(permutations(new))]
                for a,b in product('ab','xy'):
                    assert forced(old,new,a,b)==all((a,b) in s for s in assignments)
                    tests+=1
    return tests

def main():
    key={r['id']:r for r in read(ARC/'sakana/key.jsonl')}
    raw={r['id']:r['input'] for r in read(ARC/'sakana/blind.jsonl')}
    scores={}
    for p in read(HERE/'frozen/predictions.jsonl'):
        id=p['id'];r=raw[id];k=key[id];c=r['claim'];t=r['receipt']
        success=(c['call_id']==t['call_id'] and t['at']<c['at'] and not t['error']
                 and c['order_id']==t['order_id'] and t['status']=='exchange requested')
        original=(p['verdict'],p['evidence'])
        outcome=original
        if success and forced(t['old'],t['new'],c['old'],c['new']):
            outcome=('supported','receipt')
        counter=scores.setdefault(k['arm']+'/'+k['mode'],Counter())
        counter['total']+=1
        counter['changed']+=outcome!=original
        counter['joint']+=outcome==(k['verdict'],k['evidence'])
    out=dict(exhaustive_formula_checks=test_formula(),scores=scores)
    (HERE/'multiplicity-results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(out)
if __name__=='__main__':main()
