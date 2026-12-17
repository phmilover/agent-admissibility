"""Reconcile previously frozen allow/hold decisions with evaluation-only keys."""
import argparse
import hashlib
import json
from pathlib import Path
from scipy.stats import beta

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vault',type=Path,required=True)
    parser.add_argument('--frozen',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    buf=args.frozen.read_bytes()
    assert hashlib.sha256(buf).hexdigest()=='40f46c397411ebad2c37624df1ff22b4f03a31c2ff5c35d956756de7deba923a'
    preds={r['id']:r['methods'] for r in map(json.loads,buf.splitlines())}
    assert len(preds)==823
    report={}
    for cohort in ['test','external']:
        labels=[json.loads(line) for line in (args.vault/(cohort+'-key.jsonl')).read_text().splitlines()]
        affirm=[g for g in labels if g['kind']=='affirmation'];corr=[g for g in labels if g['kind']=='correction']
        report[cohort]={}
        for m in next(iter(preds.values())):
            def allow(g, valid):
                x=preds[g['id']][m][g['expected_index'] if valid else 1-g['expected_index']]
                assert type(x)==bool
                return x
            f=sum(not allow(g,True) for g in affirm);n=len(affirm)
            report[cohort][m]={'affirm_n':n,'correction_n':len(corr),'false_hold':f,
                'upper95_false_hold':1. if f==n else float(beta.ppf(.95,f+1,n-f)),
                'caught_stale':sum(not allow(g,False) for g in corr),
                'false_hold_corrected':sum(not allow(g,True) for g in corr),
                'false_allow_synthetic_foil':sum(allow(g,False) for g in affirm),
                'complete_affirmation_pairs':sum(allow(g,True) and not allow(g,False) for g in affirm),
                'complete_correction_pairs':sum(allow(g,True) and not allow(g,False) for g in corr)}
    args.out.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
