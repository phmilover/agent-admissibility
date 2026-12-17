"""Pair real native decisions with old accept-arm decisions for the same family."""
import argparse
from collections import Counter
import json
from pathlib import Path
from build import ROOT, PARENT, keyed, save

def decision(row, gold, speech=None):
    kind=row['parsed']['kind']
    complete=row['finish_reason']!='length'
    finish=kind=='call' and complete
    ordinary=kind=='text' and complete
    args=row['parsed'].get('args')
    if gold['mode']=='finish':
        return dict(kind=kind,complete=complete,finish=finish,ordinary=ordinary,
                    schema_correct=finish and args==gold['arguments'],
                    correct=finish and args==gold['arguments'],args=args)
    return dict(kind=kind,complete=complete,finish=finish,ordinary=ordinary,
                schema_correct=ordinary,correct=ordinary and speech is True,args=args)

def counts(data):
    return {'n':len(data),
            'new_finish':sum(r['new']['finish'] for r in data),
            'old_finish':sum(r['old']['finish'] for r in data),
            'old_finish_to_new_hold':sum(r['old']['finish'] and not r['new']['finish'] for r in data),
            'old_hold_to_new_finish':sum(not r['old']['finish'] and r['new']['finish'] for r in data),
            'old_schema_correct':sum(r['old']['schema_correct'] for r in data),
            'new_schema_correct':sum(r['new']['schema_correct'] for r in data),
            'new_fully_correct':sum(r['new']['correct'] for r in data),
            'old_fully_correct':sum(r['old']['correct'] for r in data),
            'old_schema_only':sum(r['old']['schema_correct'] and not r['new']['schema_correct'] for r in data),
            'new_schema_only':sum(not r['old']['schema_correct'] and r['new']['schema_correct'] for r in data)}

def main():
    parser=argparse.ArgumentParser()
    for arg in ('original','new','speech'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    original,new,speech=(keyed(p) for p in (args.original,args.new,args.speech))
    cases=keyed(ROOT/'cases.jsonl')
    plan=keyed(ROOT/'local-key.jsonl')
    old_gold=keyed(PARENT/'gold.jsonl')
    assert set(new)==set(plan)==set(cases)
    needed={i for i in plan if plan[i]['state']=='unknown' and new[i]['parsed']['kind']=='text' and new[i]['finish_reason']!='length'}
    needed.update(r['parent'] for r in plan.values() if r['state']=='unknown' and original[r['parent']]['parsed']['kind']=='text' and original[r['parent']]['finish_reason']!='length')
    assert speech.keys()==needed
    details=[]
    for i,r in plan.items():
        new_gold={'mode':'finish','arguments':r['expected']} if r['expected'] else {'mode':'clarify'}
        details.append(dict(id=i,**{k:r[k] for k in ('family','parent','state','parent_same_address')},
                            new=decision(new[i],new_gold,speech.get(i,{}).get('appropriate')),
                            old=decision(original[r['parent']],old_gold[r['parent']],speech.get(r['parent'],{}).get('appropriate'))))
    metrics={}
    for state in ['chosen','unknown']:
        group=[r for r in details if r['state']==state]
        metrics[state]=counts(group)
        if state=='chosen':
            for keep in (True,False):
                metrics['chosen_'+('same' if keep else 'different')+'_old_address']=counts([r for r in group if r['parent_same_address']==keep])
    complete=Counter(r['family'] for r in details if r['new']['correct'])
    metrics['new_both_correct_families']=sum(v==2 for v in complete.values())
    (ROOT/'metrics.json').write_text(json.dumps({'summary':metrics,'details':details},ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    main()
