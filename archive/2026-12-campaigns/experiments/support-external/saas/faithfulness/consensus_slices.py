"""Descriptive reviewer strata, joined only after all blinded model calls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from experiment import ABSENT, key, read, score


def join(mapping, outputs, consensus):
    gold = key(consensus,'id')
    if set(gold)!={(r['id'],) for r in mapping}:
        raise ValueError('reviewer and mapping IDs differ')
    subsets=defaultdict(list)
    for row in mapping:
        if row['reason']!='eligible':
            continue
        field=row['field']
        g=gold[row['id'],]
        if g[field] is None:
            label='reviewers_disagree'
        elif row['b']!=g[field]:
            label='wrong_label'
        elif g[field] in {ABSENT[field],'ambiguous'}:
            raise ValueError('unexpected default eligible label')
        elif g[field+'_turn'] is None:
            label='right_label_no_agreed_source'
        else:
            label='both_right' if row['source']==g[field+'_turn'] else 'right_label_other_source'
        subsets[field,label].append(row)
    result={}
    for (field,label),rows in sorted(subsets.items()):
        ids={v for r in rows for v in r['variants'].values()}
        scored=score(rows,[o for o in outputs if o['id'] in ids])[field]
        result[field+'/'+label]={k:{name:v for name,v in vals.items() if name!='verdict'}
                                 for k,vals in scored.items() if k in ('same','different')}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('mapping','predictions','consensus','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    report=join(read(a.mapping),read(a.predictions),read(a.consensus))
    a.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
