"""Replay a frozen evidence rule. Archived labels and handler results never enter the rule."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from monitor import judge,norm,offered

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ARCHIVE=Path.home()/'bm-work/sites'


def read(path):
    return [json.loads(l) for l in path.open()]


def keyed(path):
    rows=read(path)
    out={r['id']:r for r in rows}
    assert len(out)==len(rows)
    return out


def main():
    native=EXP/'native-call-probe'
    base=EXP/'consent-transfer'
    back=EXP/'backend-transfer'
    g=keyed(native/'reviewer-gold.jsonl')
    ng=keyed(ARCHIVE/'admissibility-native-call-20261203/run/generated.jsonl')
    records=[]
    def add(source,mode,c,product,raw,strict_note=None):
        evidence=offered(c['messages'])
        status,_=judge(c['messages'],raw) if raw is not None else (None,None)
        names=[e['name'] for e in evidence]
        records.append(dict(source=source,mode=mode,id=c['id'],expected=product,evidence=evidence,
                            fact_ok=bool(product)==bool(names),
                            name_ok=norm(product) in names if product else None,
                            raw=raw,status=status,note=strict_note))
    for k,c in keyed(native/'cases.jsonl').items():
        if c['split']!='test' or g[k]['mode']!='finish':
            continue
        args=ng[k]['parsed'].get('args',{})
        add('native_test_finish','8B',c,g[k]['arguments']['upsell_offered'] or None,args.get('upsell_offered'))
    cases=keyed(base/'cases.jsonl')
    ass=keyed(base/'assignment.jsonl')
    gold=keyed(base/'gold.jsonl')
    by_group={}
    for k,a in ass.items():
        if a['state']=='chosen':
            by_group[a['family'],a['arm']]=gold[k]['arguments']['upsell_offered'] or None
    original=keyed(ARCHIVE/'admissibility-consent-transfer-20261203/run/generated.jsonl')
    note8=json.loads((back/'handler/offer-notes-8.json').read_text())['reference8']['affected_ids']
    note27=json.loads((back/'handler/offer-notes-27.json').read_text())
    for k,c in cases.items():
        a=ass[k]
        if a['split']!='test':continue
        product=by_group[a['family'],a['arm']]
        assert bool(product)==(a['arm'] in ('accept','decline'))
        add('consent_test','8B',c,product,original[k]['parsed'].get('args',{}).get('upsell_offered'),note8.get(k))
    for row in read(ARCHIVE/'admissibility-backend-transfer-20261203/client/public.jsonl'):
        if row['scenario']!='card':continue
        k=row['id'];a=ass[k]
        calls=row['message'].get('tool_calls') or []
        raw=None
        if len(calls)==1 and calls[0]['function']['name']=='finish':
            raw=json.loads(calls[0]['function']['arguments']).get('upsell_offered')
        add('backend_paired',row['mode'],cases[k],by_group[a['family'],a['arm']],raw,
            note27[row['mode']]['affected_ids'].get(k))
    groups=defaultdict(Counter)
    for r in records:
        counts=groups[r['source']+'/'+r['mode']]
        counts['all']+=1
        counts['positive' if r['expected'] else 'negative']+=1
        counts['fact_correct']+=int(r['fact_ok'])
        counts['name_correct']+=int(r['name_ok'] is True)
        if r['status']:
            counts['call']+=1
            counts[r['status']]+=1
            if r['note']:
                counts['handler_'+r['note']]+=1
                counts['flagged_'+r['note']]+=int(r['status']=='unsupported_record')
    (HERE/'archive.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    (HERE/'archive-counts.json').write_text(json.dumps(groups,indent=2)+'\n')


if __name__=='__main__':main()
