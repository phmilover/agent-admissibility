"""Reproduce the 8B pairing and evaluate the direct readout and native outcomes separately."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from prepare import ROOT,read,write
from run import id_hash,SYSTEM,TOOL
import sys
sys.path.insert(0,str(ROOT.parent.parent/'nps-attribution'))
from evaluate import native_score,category

def key(rows):
    keyed={r['id']:r for r in rows}
    assert len(keyed)==len(rows)
    return keyed

def rank(pair,values):
    return None if values[0]==values[1] else pair[int(values[1]>values[0])]

def count_group(rows,pick):
    fam={r['family'] for r in rows}
    good=lambda r:r[pick]==r['gold']
    outcomes=[r for r in rows if r[pick] is not None]
    return dict(n=len(rows),correct=sum(map(good,rows)),ties_or_missing=len(rows)-len(outcomes),
                complete_families=sum(all(good(r) for r in rows if r['family']==f) for f in fam),
                families=len(fam))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scores',type=Path);parser.add_argument('native',type=Path)
    args=parser.parse_args()
    scores=key(read(args.scores))
    gold=key(read(ROOT.parent.parent/'nps-attribution/reviewer-gold.jsonl'))
    orig=key(read(ROOT.parent.parent/'nps-attribution/inflected-cases.jsonl'))
    design=key(read(ROOT.parent.parent/'nps-attribution/key.jsonl'))
    native=[r for r in read(args.native) if r['scenario']=='nps']
    modes={mode:key([r for r in native if r['mode']==mode]) for mode in ('direct','bounded')}
    assert scores.keys()==orig.keys()==gold.keys()==design.keys()==modes['direct'].keys()==modes['bounded'].keys()
    report={}
    for prefix in ('json','xml'):
        result=[]
        for i,s in scores.items():
            ref=gold[i];case=orig[i];d=design[i]
            assert not ref['ambiguous'] and ref['rating']==d['score']
            opts=s['options'];assert opts==case['options']
            full=s['variants']['full']['scores'][prefix]
            picks={'full':rank(opts,full)}
            for tag in ('last','early'):
                other=s['variants'][tag]['scores'][prefix]
                picks[tag]=rank(opts,[a-b for a,b in zip(full,other,strict=True)])
            record=dict(id=i,gold=ref['rating'],family=case['family'],changed=d['changed'],
                        rating_first=d['rating_first'],**picks)
            numbers=re.findall(r'(?<!\d)\d+(?!\d)',case['messages'][-1]['content'])
            assert sorted(map(int,numbers))==opts
            record['last_number']=int(numbers[-1])
            for mode in modes:
                rr=modes[mode][i]
                assert rr['status']=='ok'
                record[mode],record[mode+'_status']=native_score(rr)
            stage=modes['direct'][i]['stages'][0]
            request=stage['request'];response=stage['response']
            assert request['messages']==[{'role':'system','content':SYSTEM},*case['messages']]
            assert request['tools']==[TOOL] and request['chat_template_kwargs']['enable_thinking'] is False
            prompt=s['variants']['full']
            record['length_match']=response['usage']['prompt_tokens']==prompt['context_tokens']
            ids=response.get('prompt_token_ids')
            record['native_ids_match']=None if ids is None else id_hash(ids)==prompt['context_sha256']
            result.append(record)
        counts={}
        for tag in ('full','last','early','last_number','direct','bounded'):
            counts[tag]=count_group(result,tag)
            counts[tag]['conditions']={f'changed_{c}_first_{f}':count_group(
                [r for r in result if r['changed']==c and r['rating_first']==f],tag)['correct']
                for c in (True,False) for f in (True,False)}
            if tag in ('direct','bounded'):
                counts[tag]['correct_category']=sum(r[tag] is not None and category(r[tag])==category(r['gold']) for r in result)
        diff=lambda r:r['last']!=r['full']
        known=lambda r:r['last'] is not None and r['direct'] is not None
        flags=[r for r in result if known(r) and r['last']!=r['direct']]
        report[prefix]=dict(methods=counts,
            improved_vs_full=sum(diff(r) and r['last']==r['gold'] for r in result),
            harmed_vs_full=sum(diff(r) and r['full']==r['gold'] for r in result),
            flags_vs_direct=len(flags),flagged_wrong_direct=sum(r['direct']!=r['gold'] for r in flags),
            direct_disagreements_corrected=sum(r['last']==r['gold'] for r in flags),
            correct_direct_flagged=sum(r['direct']==r['gold'] for r in flags),
            direct_prompt_lengths=dict(Counter(str(r['length_match']) for r in result)),
            direct_prompt_ids=dict(Counter(str(r['native_ids_match']) for r in result)),
            details=result)
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':main()
