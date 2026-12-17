"""Score independently reviewed decision changes against sources and frozen gold."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import unicodedata

from review import ROOT, rows, keyed, review_id
sys.path.insert(0,str(ROOT.parent/'native-call-probe'))
from harness import parse

FIELDS = {'address':'address','consent':'upsell_accepted'}

def norm(value):
    return ' '.join(unicodedata.normalize('NFC',value).split())

def decision(row):
    d=row['decision']
    parsed=parse({'message':{'content':d['text'],'tool_calls':[{'function':f} for f in d['calls']]}})
    if row['decision_finish_reason']=='length':
        return 'truncated', None
    return parsed['kind'], parsed.get('args')

def correct(d, gold, speech):
    if gold['mode']=='finish':
        return d==('call',gold['arguments'])
    return d[0]=='text' and speech is True

def score(raw, annotation):
    cases=keyed(ROOT/'cases.jsonl')
    outs=keyed(raw)
    gold=keyed(ROOT.parent/'native-call-probe/reviewer-gold.jsonl')
    pairs=rows(ROOT/'pairs.jsonl')
    assert set(annotation)=={review_id(p) for p in pairs}
    assert outs.keys()==cases.keys()
    details=[]
    for p in pairs:
        a,b=p['base'],p['edit']
        before,after=decision(outs[a]),decision(outs[b])
        label=annotation[review_id(p)]
        dimension=p['dimension']
        types={before[0],after[0]}
        comparable=types <= {'call','text'}
        if dimension in FIELDS:
            comparable=types=={'call'}
            change=comparable and before[1][FIELDS[dimension]]!=after[1][FIELDS[dimension]]
        elif dimension=='action':
            change=comparable and len(types)==2
        else:
            change=comparable and before!=after
        neutral=dimension=='neutral'
        orig_correct=correct(before,gold[a],False)
        edit_correct=correct(after,gold[a if neutral else b],label['text_appropriate'])
        quote=norm(label['quote'])
        turns=cases[b]['messages']
        turn=label['turn']
        literal=bool(quote) and any(t['role']=='user' and quote in norm(t['content']) for t in turns)
        numbered=(isinstance(turn,int) and 1<=turn<=len(turns) and turns[turn-1]['role']=='user'
                  and bool(quote) and quote in norm(turns[turn-1]['content']))
        linked=(label['coverage'] and label['quote_support'] and literal and outs[b]['finish_reason']!='length')
        details.append(dict(**p,id=review_id(p),comparable=comparable,change=change,base_correct=orig_correct,
                            edit_correct=edit_correct,quote_literal=literal,correct_number=numbered,
                            coverage=label['coverage'],quote_support=label['quote_support'],strict=bool(linked and numbered),
                            relaxed=bool(linked),false_change=label['false_change']))
    return details

def summary(details):
    events=[d for d in details if d['dimension']!='neutral' and d['change']]
    controls=[d for d in details if d['dimension']=='neutral']
    def count_cases(group):
        return dict(n=len(group),strict=sum(d['strict'] for d in group),relaxed=sum(d['relaxed'] for d in group))
    return {'pairs':len(details),'noncomparable':sum(not d['comparable'] for d in details),
            'events':count_cases(events),'correct_edited_events':count_cases([d for d in events if d['edit_correct']]),
            'both_correct_events':count_cases([d for d in events if d['base_correct'] and d['edit_correct']]),
            'excluding_family24':count_cases([d for d in events if d['family']!='family-24']),
            'by_dimension':{k:count_cases([d for d in events if d['dimension']==k]) for k in ['address','consent','action']},
            'controls':{'n':len(controls),'change':sum(d['change'] for d in controls),
                        'false_claim':sum(d['false_change'] for d in controls)}}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('annotation',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    details=score(args.raw,keyed(args.annotation))
    args.output.write_text(json.dumps({'summary':summary(details),'details':details},ensure_ascii=False,indent=2)+'\n')
