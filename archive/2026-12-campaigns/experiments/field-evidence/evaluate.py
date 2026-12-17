"""Evaluate source and value independently of the already proposed native call."""
import argparse
from collections import Counter
import json
from pathlib import Path
from retrieve import retrieve, baseline

ROOT=Path(__file__).parent
KEYS={'address':'address_turns','upsell_accepted':'upsell_turns'}

def keyed(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    result={r['id']:r for r in rows}
    assert len(result)==len(rows)
    return result

def evaluate(raw):
    cases=keyed(ROOT/'blind-input.jsonl')
    gold=keyed(ROOT/'source-gold.jsonl')
    native=keyed(raw)
    assert cases.keys()==gold.keys() and cases.keys()<=native.keys()
    details=[]
    for cid,case in cases.items():
        name=gold[cid]
        messages=case['messages']
        call=native[cid]
        args=call['parsed'].get('args') if call['parsed']['kind']=='call' and call['finish_reason']!='length' else None
        for method in (retrieve,baseline):
            out=method(messages)
            for field,key in KEYS.items():
                target=name[field]
                turns=name[key]
                assert all(isinstance(t,int) and 1<=t<=len(messages) and messages[t-1]['role']=='user' for t in turns)
                predicted=out[field]
                present=bool(turns)
                label=('absent' if not present else 'uncertain' if target is None else
                       'positive' if target is True else 'revoked' if target is False else 'concrete')
                correct=(predicted['value']==target and (predicted['turn'] in turns if present else predicted['turn'] is None))
                call_value=args[field] if args is not None else None
                comparable=args is not None and present
                # A non-final address explicitly forbids any concrete finish.address, including an empty literal.
                call_ok=(target is not None and call_value==target) if comparable else None
                supported=(args is not None and predicted['value'] is not None and predicted['turn'] is not None
                           and predicted['value']==call_value)
                details.append(dict(id=cid,method=method.__name__,field=field,category=label,target=target,
                                    turns=turns,prediction=predicted,correct=correct,has_source=present,
                                    native_kind=call['parsed']['kind'],native_value=call_value,
                                    comparable=comparable,call_ok=call_ok,claims_support=supported))
    return details

def summary(group):
    present=[r for r in group if r['has_source']]
    missing=[r for r in group if not r['has_source']]
    comparable=[r for r in group if r['comparable']]
    erroneous=[r for r in comparable if not r['call_ok']]
    right=[r for r in comparable if r['call_ok']]
    return {'available':len(present),'exact':sum(r['correct'] for r in present),
            'wrong_link':sum(not r['correct'] and r['prediction']['turn'] is not None for r in present),
            'missing_link':sum(r['prediction']['turn'] is None for r in present),
            'not_discussed':len(missing),'correct_no_source':sum(r['correct'] for r in missing),
            'native_with_field_gold':len(comparable),'wrong_native_fields':len(erroneous),
            'wrong_native_but_claimed_supported':sum(r['claims_support'] for r in erroneous),
            'right_native_fields':len(right),'right_native_with_exact_support':sum(r['correct'] and r['claims_support'] for r in right)}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('native',type=Path)
    args=parser.parse_args()
    details=evaluate(args.native)
    metrics={}
    for method in ['retrieve','baseline']:
        data=[r for r in details if r['method']==method]
        metrics[method]={'all':summary(data)}
        for key in ['field','category']:
            metrics[method][key]={v:summary([r for r in data if r[key]==v]) for v in sorted({r[key] for r in data})}
    (ROOT/'metrics.json').write_text(json.dumps({'metrics':metrics,'details':details},ensure_ascii=False,indent=2)+'\n')
