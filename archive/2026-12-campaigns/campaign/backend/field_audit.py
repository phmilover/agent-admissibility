"""Descriptive post-primary audit of each argument's *own* public tokens."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import importlib.util
spec=importlib.util.spec_from_file_location('confidence_prepare',Path(__file__).with_name('prepare.py'))
features=importlib.util.module_from_spec(spec);spec.loader.exec_module(features)
EXP,HERE=features.EXP,features.HERE
check,extract,load,parse,canonical=features.check,features.extract,features.load,features.parse,features.canonical

def auc(p,n):
    return sum((x>y)+.5*(x==y) for x in p for y in n)/(len(p)*len(n)) if p and n else None

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path);p.add_argument('out',type=Path)
    opt=p.parse_args()
    key={r['id']:r for r in load(EXP/'evaluation-key.jsonl')}
    test={r['id'] for r in load(HERE/'split.jsonl') if r['split']=='test'}
    groups=defaultdict(list);mismatch=0;decoded=0
    for row in load(opt.raw):
        if row['id'] not in test:continue
        choice=row['stages'][-1]['response']['choices'][0]
        _,call,args=parse(row)
        if not call or args is None:continue
        text=''.join(t['token'] for t in choice['logprobs']['content'])
        for m in re.finditer(r'<parameter=([a-z_]+)>(.*?)</parameter>',text,re.S):
            decoded+=1;mismatch+=int(m[2].strip().lower()!=str(args.get(m[1])).strip().lower())
        spec=key[row['id']];o=check(row,spec);scores=extract(choice)['values']
        if spec['scenario']=='nps': errors={'score':not o['correct_score']}
        elif spec['state']=='chosen' and o['schema_valid']:
            proposed=canonical('upsell_offered',args['upsell_offered']);gold=canonical('upsell_offered',spec['expected']['arguments']['upsell_offered'])
            alias=bool(gold and re.fullmatch(r'(?:услуга|предложение|продукт)\s+'+re.escape(gold),proposed) or not gold and proposed in {'нет','не предлагался','не предлагалась','не предлагали'})
            errors={'address':not o['address_correct'],'upsell_accepted':o['consent_wrong'],'upsell_offered':o['offer_string_differs'] and not alias,'reissue_confirmed':o['reissue_wrong']}
        else:continue
        for field,e in errors.items():
            value=(scores.get(field) or {}).get('mean_nll')
            groups[row['mode']+'/'+field].append((bool(e),value))
    report={}
    for k,data in groups.items():
        p=[v for e,v in data if e and v is not None];n=[v for e,v in data if not e and v is not None]
        report[k]={'eligible':len(data),'errors':sum(e for e,v in data),'measured':len(p)+len(n),'measured_errors':len(p),'own_nll_auc_on_measured':auc(p,n)}
    opt.out.write_text(json.dumps({'own_argument':report,'raw_xml_arguments_checked':decoded,'disagreements_with_native_parsing':mismatch},indent=2)+'\n')
