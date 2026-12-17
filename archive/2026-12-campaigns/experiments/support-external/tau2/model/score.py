"""Audit text-based status estimates against the final simulated MMS test."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np


def audit(rows,key,require_quote):
    matrix=defaultdict(Counter);cases=[];families=defaultdict(list)
    by_id={r['id']:r for r in rows}
    if set(by_id)!=set(key) or len(by_id)!=len(rows):raise ValueError('incomplete status cohort')
    for k,g in key.items():
        raw=by_id[k];p=raw.get('prediction') or {};val=p.get('customer_reported_mms','invalid')
        live=g['can_send_mms']
        if type(live) is not bool:raise ValueError('expected simulator boolean')
        verdict=val if val in ('working','failing','unknown') else 'invalid'
        evidence_ok=(raw.get('source_shape_valid') is True) if require_quote else None
        matrix['device_working' if live else 'device_failing'][verdict]+=1
        cases.append(dict(id=k,family=g['family'],device_working=live,predicted=verdict,
                          source_turn=p.get('source_turn'),source_shape_valid=evidence_ok))
        families[g['family']].append([int(verdict in ('working','failing')),int(verdict=='failing' and not live),
                                      int(not live),int(verdict=='working' and not live),int(verdict=='working'),
                                      int(verdict=='failing' and live),int(live)])
    c=np.array([np.sum(v,axis=0) for v in families.values()])
    total=c.sum(axis=0)
    rng=np.random.default_rng(20261203)
    b=c[rng.integers(len(c),size=(10000,len(c)))].sum(axis=1)
    def ratio(i,j):
        ok=b[:,j]>0
        return dict(numerator=int(total[i]),denominator=int(total[j]),
                    fraction=float(total[i]/total[j]) if total[j] else None,
                    family_ci95=np.quantile(b[ok,i]/b[ok,j],[.025,.975]).tolist() if np.any(ok) else None)
    return dict(n=len(cases),families=len(c),spoken_status_available=int(total[0]),matrix=matrix,
                failure_detection=ratio(1,2),false_success_given_failing=ratio(3,2),
                faulty_among_working_claims=ratio(3,4),false_alarm_given_working=ratio(5,6),
                traceable_non_unknown=sum(r['predicted'] in ('working','failing') and r['source_shape_valid'] is True for r in cases) if require_quote else None,
                cases=cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('native',type=Path);p.add_argument('key',type=Path)
    p.add_argument('--require-quote',action='store_true');p.add_argument('--always-working',action='store_true')
    a=p.parse_args()
    key={r['id']:r for r in map(json.loads,a.key.open())}
    rows=([dict(id=i,prediction=dict(customer_reported_mms='working')) for i in key] if a.always_working else list(map(json.loads,a.native.open())))
    print(json.dumps(audit(rows,key,a.require_quote),indent=2))
