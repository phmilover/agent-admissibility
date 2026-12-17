"""Family bootstrap for paired native modes and source attribution baselines."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from lexical import locate


def summarize(group):
    balanced = {len(a) for a in group.values()}
    if len(balanced) != 1 or not group:
        raise ValueError("unbalanced family comparison")
    family_means = np.array([np.mean(group[f]) for f in sorted(group)])
    boot = np.random.default_rng(20261203).choice(family_means, (10000, len(family_means))).mean(axis=1)
    return dict(n=sum(map(len, group.values())), families=len(group), difference=float(family_means.mean()),
                family_ci95=np.quantile(boot, [.025, .975]).tolist())


def by_id(path):
    return {r['id']:r for r in map(json.loads, path.open())}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('native','attribution','key','cases'):
        p.add_argument(name, type=Path)
    opt = p.parse_args()
    key, cases = by_id(opt.key), by_id(opt.cases)
    sets = defaultdict(lambda: defaultdict(list))
    native = {(r['id'],r['mode']):r for r in json.loads(opt.native.read_text())['rows']}
    for k,g in key.items():
        fields = ('resolved','escalate')
        responses = [native[k,m]['actual'] for m in ('direct','bounded')]
        for measure in (*fields,'joint'):
            incl = fields if measure == 'joint' else (measure,)
            correct = [a is not None and all(a[f] == g['expected'][f] for f in incl) for a in responses]
            sets['bounded_minus_direct/'+measure][g['family']].append(int(correct[1])-int(correct[0]))
    rows = json.loads(opt.attribution.read_text())['rows']
    assert len(rows) == len(key)*2 and len({(r['id'],r['field']) for r in rows}) == len(rows)
    for r in rows:
        k,f = r['id'],r['field']
        g = key[k]
        lex_correct = locate(cases[k]['messages'],f) == g[f+'_turn']-1
        for other,value in [('lexical',lex_correct),('loo',r['loo_correct']),('last_informative_oracle',r['latest_thematic_correct'])]:
            sets[f'contextcite_minus_{other}/{f}'][g['family']].append(int(r['top_correct']) - int(value))
    print(json.dumps({k:summarize(v) for k,v in sets.items()},indent=2))
