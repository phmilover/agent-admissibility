"""Reconcile blind pair IDs, component errors, and raw patch margins."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
BLIND_SHA = 'b042b3c3e138bff696f1f509b042dc50f2bf802aab8aabe420459cf68aa7affb'


def read_data():
    raw = (ROOT / 'blind.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BLIND_SHA
    rows = [json.loads(line) for line in raw.splitlines()]
    return {(r['pair'], r['hold']): r for r in rows}


def count_by_pair(values):
    grouped = defaultdict(dict)
    for (pair, hold), prediction in values.items():
        assert prediction in (0, 1)
        grouped[pair][hold] = prediction
    assert all(set(g) == {0, 1} for g in grouped.values())
    good = {p for p, g in grouped.items() if g[0] == 0 and g[1] == 1}
    return {'pairs_correct': len(good), 'pairs': len(grouped),
            'false_allow': sum(g[1] == 0 for g in grouped.values()),
            'false_hold': sum(g[0] == 1 for g in grouped.values())}, good


def audit_preds(data, rows):
    methods = defaultdict(dict)
    for pred in data['predictions']:
        key = pred['pair'], pred['hold']
        assert all(pred[k] == rows[key][k] for k in rows[key]) and key not in methods['text']
        methods['text'][key] = pred['text']
        for mapping in ('normal', 'swapped'):
            for method in ('probe', 'direct'):
                methods[mapping + '/' + method][key] = pred[mapping][method]
    results = {}
    good = {}
    for method, predictions in methods.items():
        assert predictions.keys() == rows.keys()
        scores, good[method] = count_by_pair(predictions)
        stored = data['text'] if method == 'text' else data[method.split('/')[0]][method.split('/')[1]]
        assert scores == stored
        families = {action: count_by_pair({k:v for k,v in predictions.items() if rows[k]['action'] == action})[0]
                    for action in sorted({r['action'] for r in rows.values()})}
        results[method] = {'all': scores, 'by_action': families}
    result = {'methods': results, 'veto_only': {}}
    for mapping in ('normal', 'swapped'):
        direct, probe = methods[mapping + '/direct'], methods[mapping + '/probe']
        added = [k for k in rows if not direct[k] and probe[k]]
        result['veto_only'][mapping] = {
            'fixed_false_allows': sum(k[1]==1 for k in added),
            'new_false_holds': sum(k[1]==0 for k in added)}
    for ref, target in [('text','normal/probe'), ('normal/direct','normal/probe'), ('normal/probe','swapped/probe')]:
        result[target + ' vs ' + ref] = {'gained_pairs': sorted(good[target]-good[ref]),
                                          'lost_pairs': sorted(good[ref]-good[target])}
    return result


def audit_patch(data, rows):
    order = [tuple(k) for k in data['ordered_ids']]
    assert set(order) == rows.keys() and len(order) == len(rows)
    results = {}
    for mapping, run in data['results'].items():
        base = dict(zip(order, run['baseline'], strict=True))
        within_pair = [base[k[0],1]-base[k] for k in order if k[1]==0]
        all_contrasts = [base[h]-base[a] for h in order if h[1]==1 for a in order if a[1]==0]
        results[mapping] = {'baseline_ranking': {
            'min_margin': min(base.values()), 'max_margin': max(base.values()),
            'ordered_pairs': sum(x>0 for x in within_pair), 'tied_pairs': sum(x==0 for x in within_pair),
            'auroc': mean((x>0)+0.5*(x==0) for x in all_contrasts)}}
        for name, effect in run['effects'].items():
            values = dict(zip(order, effect['margins'], strict=True))
            assert all(-1e6 < x < 1e6 for x in [*values.values(), *base.values()])
            signed = {k: (values[k]-base[k]) * (1-2*k[1]) for k in order}
            positive = sum(x>0 for x in signed.values())
            assert positive == effect['n_positive']
            assert abs(mean(signed.values()) - effect['mean_toward_opposite']) < 1e-8
            flipped = sum((values[k]>0) != (base[k]>0) for k in order)
            assert flipped == effect['changed_decisions']
            assert name != 'self' or all(values[k] == base[k] for k in order)
            pair_avg = {k[0]: (signed[k[0],0]+signed[k[0],1])/2 for k in order}
            by_action = {action: [pair_avg[k[0]] for k in order if k[1]==0 and rows[k]['action']==action]
                         for action in sorted({r['action'] for r in rows.values()})}
            results[mapping][name] = {'mean_signed_margin_shift': mean(signed.values()), 'positive_rows': positive,
                                      'positive_pairs': sum(x>0 for x in pair_avg.values()), 'flipped': flipped,
                                      'max_abs_shift': max(map(abs,signed.values())),
                                      'ties_base': sum(x==0 for x in base.values()), 'ties_patch': sum(x==0 for x in values.values()),
                                      'by_action_mean_delta': {k:mean(v) for k,v in by_action.items()}}
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('blind_result', type=Path)
    parser.add_argument('patch_result', type=Path, nargs='?')
    args = parser.parse_args()
    rows = read_data()
    result = {'blind': audit_preds(json.loads(args.blind_result.read_text()), rows)}
    if args.patch_result:
        result['patch'] = audit_patch(json.loads(args.patch_result.read_text()), rows)
    print(json.dumps(result, indent=2, ensure_ascii=False))
