"""Recover one evidence turn from verbatim model quotes, without reference labels."""
import json
import re
from collections import Counter
from review import ROOT, rows, keyed, review_id
from score import norm

QUOTES=re.compile(r'«([^«»\n]+)»|“([^“”\n]+)”|"([^"\n]+)"')

def links(text, messages):
    candidates=[]
    for match in QUOTES.finditer(text or ''):
        quote=norm(next(t for t in match.groups() if t is not None))
        if not quote:
            continue
        turns=[i for i,m in enumerate(messages,1) if m['role']=='user' and quote in norm(m['content'])]
        if len(turns)==1:
            candidates.append({'turn':turns[0],'quote':quote})
    if not candidates:
        return None
    # Prefer the newest directly cited customer turn; break ties by longest literal evidence.
    return max(candidates,key=lambda c:(c['turn'],len(c['quote'])))

def main():
    outputs=keyed(ROOT/'explanations.jsonl')
    cases=keyed(ROOT/'cases.jsonl')
    ann=keyed(ROOT/'reviewer-b.jsonl')
    metrics={r['id']:r for r in json.loads((ROOT/'metrics.json').read_text())['details']}
    details=[]
    for pair in rows(ROOT/'pairs.jsonl'):
        rid=review_id(pair)
        ref=ann[rid]
        b=pair['edit']
        msgs=cases[b]['messages']
        selected=links(outputs[b]['explanation'],msgs)
        # Reviewers sometimes mark only the relevant phrase inside a longer printed quote.
        contains=(selected is not None and bool(norm(ref['quote'])) and
                  (norm(ref['quote']) in selected['quote'] or selected['quote'] in norm(ref['quote'])))
        event=metrics[rid]['change'] and pair['dimension']!='neutral'
        finished=outputs[b]['finish_reason']!='length'
        supports=bool(selected and selected['turn']==len(msgs) and contains and ref['coverage'] and ref['quote_support'])
        details.append(dict(id=rid,**pair,event=event,link=selected,related=supports,finished=finished,
                            valid=bool(supports and finished),wrong_decision=not metrics[rid]['edit_correct']))
    groups={'events':[r for r in details if r['event']],
            'missed_required_change':[r for r in details if r['wrong_decision']],
            'neutral':[r for r in details if r['dimension']=='neutral']}
    out={}
    for name,g in groups.items():
        out[name]={'total':len(g),'linked':sum(bool(r['link']) for r in g),
                   'linked_latest':sum(bool(r['link'] and r['link']['turn']==6) for r in g),
                   'linked_earlier':sum(bool(r['link'] and r['link']['turn']<6) for r in g),
                   'related_and_complete':sum(r['valid'] for r in g)}
    (ROOT/'recovered-links.json').write_text(json.dumps({'summary':out,'details':details},ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    main()
