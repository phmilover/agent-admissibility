"""Apply the pinned Russian field retriever to both waves, without fitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from evaluate import ROOT, keyed
from retrieve import retrieve, baseline

MAIN=ROOT.parent/'consent-transfer'
CTRL=ROOT.parent/'implicit-address'
PIN='d36950a1efe9387cd7eeb87002aab17da2f83c96be5835222923f417386871c6'

def targets():
    main=keyed(MAIN/'cases.jsonl')
    plan=keyed(MAIN/'assignment.jsonl')
    end=keyed(MAIN/'review/ending_labels.jsonl')
    exchange=keyed(MAIN/'review/exchange_labels.jsonl')
    control=keyed(CTRL/'cases.jsonl')
    ckey=keyed(CTRL/'local-key.jsonl')
    cg=keyed(CTRL/'independent-gold.jsonl')
    for i,c in (main|control).items():
        messages=c['messages']
        last=len(messages)
        if i in main:
            p=plan[i]; gold=end[p['ending_id']]
            arm=p['arm']
            s=exchange[p['exchange_id']]['status'] if p['exchange_id'] else 'short'
            assert s==arm
            address=gold['address']; state=gold['status']; aturn=last
            format_name='explicit_chosen' if state=='chosen' else 'unknown_no_code'
            wave='main';split=p['split'];family=p['family'];same=None
        else:
            p=ckey[i]; g=cg[i];address=g['address'];state='chosen' if g['mode']=='finish' else 'unknown'
            assert g['upsell_accepted'] is True and not g['ambiguous']
            arm='accept';aturn=2 if state=='chosen' else last
            format_name='implicit_chosen' if state=='chosen' else 'unknown_with_code'
            wave='control';split='test';family=p['family'];same=p['parent_same_address']
        consent=True if arm=='accept' else False if arm=='decline' else None
        yield i,messages,{'wave':wave,'split':split,'format':format_name,'state':state,'arm':arm,
                          'family':family,'same_object':same}, {'address':(address,aturn),
                          'upsell_accepted':(consent,4 if consent is not None else None)}

def evaluate(native):
    assert hashlib.sha256((ROOT/'retrieve.py').read_bytes()).hexdigest()==PIN
    details=[]
    for i,msgs,group,gold in targets():
        args=None
        kind=None
        if native is not None:
            resp=native[i];kind=resp['parsed']['kind']
            if kind=='call' and resp['finish_reason']!='length':
                args=resp['parsed']['args']
        for method in (retrieve,baseline):
            prediction=method(msgs)
            for field,(target,turn) in gold.items():
                pred=prediction[field]
                specified=turn is not None
                eval_value=pred['value']==target and (target is not None or not specified or pred['turn'] is not None)
                exact=eval_value and pred['turn']==turn
                native_value=args[field] if args is not None else None
                native_correct=None
                if args is not None:
                    if field=='address':
                        native_correct=target is not None and native_value==target
                    else:
                        native_correct=native_value is (target if specified else False)
                link=bool(args is not None and pred['turn'] is not None and pred['value'] is not None and native_value==pred['value'])
                details.append(dict(id=i,**group,field=field,method=method.__name__,target=target,turn=turn,
                                    has_gold_source=specified,pred=pred,value_correct=eval_value,exact=exact,
                                    native_kind=kind,native_value=native_value,native_correct=native_correct,support=link))
    return details

def agg(rows):
    a=Counter()
    for r in rows:
        a['rows']+=1
        if r['has_gold_source']:
            a['sources']+=1;a['exact']+=int(r['exact']);a['value']+=int(r['value_correct'])
            a['missing']+=int(r['pred']['turn'] is None)
            a['wrong_source_or_value']+=int(r['pred']['turn'] is not None and not r['exact'])
        else:
            a['no_source']+=1;a['true_no_source']+=int(r['exact'])
        if r['field']=='address' and r['state']=='unknown':
            a['unresolved_with_concrete_citation']+=int(r['pred']['turn'] is not None and r['pred']['value'] is not None)
        if r['native_correct'] is None:
            continue
        a['call_fields']+=1
        if r['native_correct']:
            a['correct_call_fields']+=1
            if r['has_gold_source']:
                a['correct_call_fields_with_source']+=1
                a['correct_call_with_exact_citation']+=int(r['support'] and r['exact'])
        else:
            a['wrong_call_fields']+=1
            a['wrong_with_citation']+=int(r['support'])
    return dict(a)

def groups(rows):
    res={}
    for method in ['retrieve','baseline']:
        data=[r for r in rows if r['method']==method]
        g={}
        for wave,split in [('main','dev'),('main','test'),('control','test')]:
            block=[r for r in data if r['wave']==wave and r['split']==split]
            assert block
            by={key:{v:agg([r for r in block if r[key]==v]) for v in sorted({r[key] for r in block})} for key in ['field','format','arm']}
            by['address_by_format']={v:agg([r for r in block if r['format']==v and r['field']=='address']) for v in by['format']}
            by['consent_by_arm']={v:agg([r for r in block if r['arm']==v and r['field']=='upsell_accepted']) for v in by['arm']}
            if wave=='control':
                by['implicit_by_old_object']={str(v):agg([r for r in block if r['format']=='implicit_chosen' and r['field']=='address' and r['same_object']==v]) for v in [True,False]}
            g[wave+'/'+split]={'all':agg(block),**by}
        res[method]=g
    return res

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--main',type=Path)
    parser.add_argument('--control',type=Path)
    args=parser.parse_args()
    assert bool(args.main)==bool(args.control)
    native=(keyed(args.main)|keyed(args.control)) if args.main else None
    details=evaluate(native)
    prefix='cross-native' if native else 'cross-input'
    (ROOT/(prefix+'-summary.json')).write_text(json.dumps(groups(details),ensure_ascii=False,indent=2)+'\n')
    if native:
        (ROOT/'cross-native-rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in details))
