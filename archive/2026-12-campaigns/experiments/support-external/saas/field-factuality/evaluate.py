"""Reproduce the fixed field-and-source calibration from archived native observations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rating(row, labels):
    field=row['field']
    if labels[field] is None:
        return 'reader_disagreement'
    if labels[field]!=row['b']:
        return 'different_label'
    if labels[field+'_turn'] is None:
        return 'reader_source_uncertain'
    return 'confirmed' if labels[field+'_turn']==row['source'] else 'different_source'


def candidates(archive, reference):
    local=load(archive/'faithfulness/local.jsonl')
    native=load(archive/'faithfulness/model/native.jsonl')
    obs={r['id']:r for r in native}
    refs={r['id']:r for r in load(reference)}
    assert len(obs)==len(native)==223 and all(r['status']=='ok' and r['mode']=='A' for r in native)
    assert len(local)==len({(r['id'],r['field']) for r in local})==200
    assert {r['id'] for r in local}==set(refs) and len(refs)==100
    cards={i:[] for i in refs}
    for r in local:
        if r['reason']=='default_b':
            continue
        if r['reason']!='eligible':
            raise ValueError(f"unscored candidate: {r['reason']}")
        f=r['field'];b=r['b']
        measured={name:obs[i]['prediction'][f] for name,i in r['variants'].items()}
        bits=[r['a']==b,measured['keep_source']==b,measured['drop_source']!=b and measured['drop_control']==b]
        cards[r['id']].append(dict(field=f,label=b,turn=r['source'],bits=bits,
                                   score=sum(bits),evidence=rating(r,refs[r['id']])))
    return cards


def summary(cards, threshold):
    out=Counter();judgments=Counter();fields=Counter()
    for claims in cards.values():
        selected=[c for c in claims if c['score']>threshold]
        supported=[c for c in selected if c['evidence']=='confirmed']
        count_wrong=sum(c['evidence'] in {'different_label','different_source'} for c in selected)
        count_uncertain=sum(c['evidence'] in {'reader_disagreement','reader_source_uncertain'} for c in selected)
        out.update(dict(cards=1, initial_empty_cards=not claims, published_cards=bool(selected),
            newly_empty_cards=bool(claims) and not selected, empty_cards=not selected,
            cards_unconfirmed=len(selected)!=len(supported),cards_known_mismatch=count_wrong>0,
            cards_reader_uncertain=count_uncertain>0,possible_fields=2,
            initially_unproposed_fields=2-len(claims),published_fields=len(selected),
            confirmed_fields=len(supported),known_mismatch_fields=count_wrong,
            reader_uncertain_fields=count_uncertain,unconfirmed_fields=len(selected)-len(supported)))
        for c in selected:
            judgments[c['evidence']]+=1
            fields[c['field']+'/'+c['evidence']]+=1
    return dict(counts=dict(out),judgments=dict(judgments),by_field=dict(fields))


def evaluate(cards):
    ids=sorted(cards,key=lambda i:hashlib.sha256(('field-factuality-v1/'+i).encode()).hexdigest())
    cal={i:cards[i] for i in ids[:50]}
    test={i:cards[i] for i in ids[50:]}
    # -1 is below every real score 0–3 and thus represents minus infinity exactly.
    maxima={i:max((c['score'] for c in claims if c['evidence']!='confirmed'),default=-1) for i,claims in cal.items()}
    threshold=sorted(maxima.values())[48]
    any_score=summary(test,-1);kept=summary(test,threshold)
    a=any_score['counts'];b=kept['counts']
    criteria=dict(at_most_two=b['cards_unconfirmed']<=2,
                  strictly_fewer=b['cards_unconfirmed']<a['cards_unconfirmed'],
                  retains_half=a['confirmed_fields']>0 and b['confirmed_fields']*2>=a['confirmed_fields'])
    result=dict(n_cal=len(cal),n_test=len(test),calibration_maxima=dict(Counter(maxima.values())),
                threshold=threshold,baseline=any_score,filtered=kept,criteria=criteria,
                passes=all(criteria.values()),calibration_baseline=summary(cal,-1))
    records=[dict(id=i,split='cal' if i in cal else 'test',claims=cards[i]) for i in ids]
    return result,records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','reference','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    stats,rows=evaluate(candidates(a.archive,a.reference))
    a.output.mkdir(exist_ok=True,parents=True)
    (a.output/'metrics.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
    (a.output/'cards.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
