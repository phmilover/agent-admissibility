"""Descriptive overlap only: the diagnostic distribution is for a direct forced field."""
import argparse
from collections import Counter
import json
from pathlib import Path
from design import sign

def summarize(explanation,native):
    outputs={(r['id'],r['mode']):r for r in native['rows']}
    buckets={}
    for e in explanation['rows']:
        field=e['field']
        score=sign(e['full_observed'])
        picked=(score>0) if score else None
        for mode in ('direct','bounded'):
            b=buckets.setdefault(mode+'/'+field,Counter())
            n=outputs[e['id'],mode]
            b['all']+=1
            if n['actual'] is None:
                b['native_unavailable']+=1
                continue
            value=n['actual'][field]
            correct=value==e['gold']
            label='correct' if correct else 'wrong'
            b['native_'+label]+=1
            b['top_correct_when_native_'+label]+=int(e['top_correct'])
            if picked is None:
                b['forced_tie']+=1
            elif picked!=value:
                b['forced_disagrees_when_native_'+label]+=1
    return buckets

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('diagnostics',type=Path);p.add_argument('native',type=Path)
    a=p.parse_args()
    print(json.dumps(summarize(json.loads(a.diagnostics.read_text()),json.loads(a.native.read_text())),indent=2))
