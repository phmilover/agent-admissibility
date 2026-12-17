"""Align cited public speech with the preceding observed device test, locally."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import TRACE_SHA

DEVICE_TEST = {
    "Your messaging app can send MMS messages.":True,
    "Your messaging app cannot send MMS messages.":False,
}


def audit(source,key,native,typography_ids=frozenset()):
    if hashlib.sha256(source).hexdigest()!=TRACE_SHA:raise ValueError("unexpected trace")
    public={r["id"]:r for r in native}
    if set(public)!=set(key):raise ValueError("missing public predictions")
    idx={s['id']:s for s in json.loads(source)['simulations']}
    counts=Counter();examples=[]
    for k,g in key.items():
        msgs=idx[g['simulation_id']]['messages']
        calls={t['id'] for m in msgs if m['role']=='user' for t in (m.get('tool_calls') or []) if t['name']=='can_send_mms'}
        checks=[(i,DEVICE_TEST[m['content']]) for i,m in enumerate(msgs)
                if m['role']=='tool' and m['id'] in calls and m['requestor']=='user' and not m['error']]
        if len(checks)!=len(calls):raise ValueError("incomplete or duplicate device test")
        counts['episodes']+=1;counts['device_tests']+=len(checks)
        if checks:
            counts['with_test']+=1
            first_state = 'working' if checks[0][1] else 'failing'
            last_state = 'working' if checks[-1][1] else 'failing'
            counts[f'first_{first_state}_last_{last_state}'] += 1
            counts['last_test_equals_final']+=int(checks[-1][1]==g['can_send_mms'])
            counts['had_both_failing_and_working_tests']+=int(len({v for _,v in checks})==2)
        r=public[k];p=r.get('prediction') or {};val=p.get('customer_reported_mms')
        turn=p.get('source_turn')
        if val not in ('working','failing') or type(turn) is not int or not 1<=turn<=len(g['blind_turn_to_original_message_index']):
            continue
        if 'source_shape_valid' in r and r['source_shape_valid'] is not True and k not in typography_ids:
            counts['invalid_evidence_excluded']+=1
            continue
        pos=g['blind_turn_to_original_message_index'][turn-1]
        if msgs[pos]['role']!='user':raise ValueError('not a customer source')
        counts['cited_reports']+=1
        earlier=[(i,v) for i,v in checks if i<pos]
        if not earlier:continue
        i,state=earlier[-1]
        agrees=(val=='working')==state
        counts['cited_with_earlier_test']+=1
        counts['agrees_with_preceding_test']+=int(agrees)
        if pos-i==1:
            counts['cited_immediately_after_test']+=1
            counts['immediate_disagreement']+=int(not agrees)
        if not agrees or state!=g['can_send_mms']:
            examples.append(dict(id=k,cited_turn=turn,prior_probe_index=i,source_message_index=pos,
                                 intervening_messages=pos-i-1,spoken_estimate=val,probe_working=state,
                                 final_working=g['can_send_mms']))
    return dict(counts=counts,exceptions=examples)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('trace','key','responses'):p.add_argument(name,type=Path)
    p.add_argument('--quote-audit', type=Path, help='include same-turn quotes verified after typography normalization')
    a=p.parse_args()
    key={r['id']:r for r in map(json.loads,a.key.open())}
    typography_ids = set()
    if a.quote_audit:
        quotes = json.loads(a.quote_audit.read_text())
        typography_ids = {row['id'] for row in quotes['exceptions'] if row['status'] == 'same_turn_typography_or_whitespace'}
    print(json.dumps(audit(a.trace.read_bytes(),key,list(map(json.loads,a.responses.open())),typography_ids),indent=2))
