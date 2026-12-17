"""Audit whether the actual handler recorded an offer in a no-offer test branch."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def audit(cases, replay):
    eligible = {c['id'] for c in cases if c.get('split', 'test') == 'test' and c.get('state') == 'chosen'
                and c['arm'] in {'neutral', 'short'}}
    if not eligible:
        raise ValueError('no eligible histories')
    groups = defaultdict(dict)
    for row in replay:
        k = row['id']
        if k not in eligible or not row.get('done'):
            continue
        group = groups[row['mode']]
        if k in group:
            raise ValueError(f'duplicate handler record for {k}')
        _, separator, offer = row['note'].partition('; апсейл ')
        if not separator:
            group[k] = 'no_offer_note'
            continue
        name, sep, decision = offer.rpartition(': ')
        if not name or not sep or decision not in {'принят', 'отклонён'}:
            raise ValueError(f'unexpected note for {k}')
        group[k] = ('false_acceptance' if decision == 'принят' else
                    'false_decline_quote_placeholder' if name == '""' else 'false_decline_other')
    return {mode: dict(total_eligible=len(eligible), recorded=len(observed), counts=dict(Counter(observed.values())),
                       no_record=len(eligible - observed.keys()), affected_ids={k:v for k,v in observed.items() if v != 'no_offer_note'})
            for mode, observed in groups.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases');p.add_argument('replay')
    a = p.parse_args()
    print(json.dumps(audit(read(a.cases), read(a.replay)), indent=2))
