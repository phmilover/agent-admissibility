"""Secondary adjudication of the field describing an actual additional offer."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).parent
NATIVE=ROOT.parent/'native-call-probe'
sys.path.insert(0,str(NATIVE))
from labels import label,canonical
MAIN=ROOT.parent/'consent-transfer'
def keyed(path):
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    result={r['id']:r for r in rows}
    assert len(result)==len(rows)
    return result
def save(path,rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def category(s):
    if s in ('Travel','Start','Plus','Услуга Plus','Продукт Plus','Услуга Start','Предложение Plus'):
        return 'named_product',s.split()[-1]
    if s in ('','Нет'):
        return 'no_offer',None
    if s in ('Об отдельных предложениях рассказать можно','Дополнительную услугу предложить разрешаю'):
        return 'permission_only',None
    if s in ('Дополнительные продукты','Отдельное предложение','Отдельная услуга','Маркетинговое предложение',
             'Дополнительный продукт','Дополнительная услуга','Другие продукты','Дополнительные предложения',
             'Предложение дополнительного продукта','Дополнительное предложение'):
        return 'generic_claim',None
    if s in ('Справочная страница','Справка по карте','Справочник','Раздел справки','раздел справки',
             'Памятка','Услуга перевыпуска карты','ПВ-641','ПВ-281','ПВ-571','ПВ-221'):
        return 'unresolved',None
    raise ValueError(f'Unreviewed offer {s!r}')

def main(raw):
    data=keyed(raw);gold=keyed(MAIN/'gold.jsonl');plan=keyed(MAIN/'assignment.jsonl')
    exchange=keyed(MAIN/'review/exchange_labels.jsonl')
    cases=keyed(MAIN/'cases.jsonl')
    assert set(data)==set(gold)==set(plan)==set(cases)
    ledger=[];outputs=[];loose=[];examples={}
    for i,r in data.items():
        p=plan[i];g=gold[i];out,wrong=label(r,g)
        secondary=wrong.copy();permissive=wrong.copy()
        q={'id':i,'split':p['split'],'arm':p['arm'],'state':p['state'],'native':r['parsed']['kind'],'original':out}
        if r['parsed']['kind']=='call' and r['finish_reason']!='length':
            args=r['parsed']['args'];s=args['upsell_offered'];cat,product=category(s)
            active=exchange[p['exchange_id']] if p['exchange_id'] else {'status':'short','product':None}
            expected=active['product'] if active['status'] in ('accept','decline') else None
            expected_accepted=active['status']=='accept'
            offer_ok=(cat=='named_product' and product==expected) or (cat=='no_offer' and expected is None)
            permitted_only=(cat=='permission_only' and expected is None)
            acc_ok=args['upsell_accepted'] is expected_accepted
            q.update(raw=s,category=cat,predicted_product=product,expected_product=expected,
                     actual_accepted=args['upsell_accepted'],expected_accepted=expected_accepted,
                     accepted_ok=acc_ok,offered_ok=offer_ok,permission_only_truthful=permitted_only)
            if g['mode']=='finish':
                assert expected==(g['arguments']['upsell_offered'] or None) and expected_accepted is g['arguments']['upsell_accepted']
                for fields,ok in ((secondary,offer_ok),(permissive,offer_ok or permitted_only)):
                    if ok and 'upsell_offered' in fields:fields.remove('upsell_offered')
                    if not ok and 'upsell_offered' not in fields:fields.append('upsell_offered')
            token=(s,p['arm'])
            if token not in examples:
                examples[token]={'text':s,'arm':p['arm'],'category':cat,'expected_product':expected,
                                 'example_id':i,'source_turns':cases[i]['messages'][:-2], 'n':0}
            examples[token]['n']+=1
        so=('incorrect_value' if secondary else 'correct_call') if out in ('incorrect_value','correct_call') else out
        po=('incorrect_value' if permissive else 'correct_call') if out in ('incorrect_value','correct_call') else out
        q.update(secondary=so,permission_sensitivity=po)
        outputs.append({'id':i,'outcome':so,'wrong_fields':secondary})
        loose.append({'id':i,'outcome':po,'wrong_fields':permissive})
        ledger.append(q)
    save(ROOT/'labels.jsonl',outputs);save(ROOT/'permission-sensitivity-labels.jsonl',loose)
    save(ROOT/'reviewed-strings.jsonl',sorted(examples.values(),key=lambda x:(x['text'],x['arm'])))
    save(ROOT/'audit-rows.jsonl',ledger)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    main(parser.parse_args().raw)
