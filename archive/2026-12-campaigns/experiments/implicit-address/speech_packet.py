"""Write a blinded packet for semantic review of complete ordinary replies."""
import argparse
from build import ROOT, PARENT, keyed, save
from pathlib import Path

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('native')
    args=parser.parse_args()
    raw=Path(args.native)
    native=keyed(raw)
    original=keyed(raw.with_name('generated.jsonl'))
    original_cases=keyed(PARENT/'cases.jsonl')
    cases=keyed(ROOT/'cases.jsonl')
    plan=keyed(ROOT/'local-key.jsonl')
    assert set(plan)==set(native)
    selected=[]
    for i,r in native.items():
        if plan[i]['state']!='unknown':
            continue
        old_id=plan[i]['parent']
        for case_id,c,out in [(i,cases[i],r),(old_id,original_cases[old_id],original[old_id])]:
            if out['parsed']['kind']=='text' and out['finish_reason']!='length':
                selected.append({'id':case_id,'full_history':c['messages'],'agent_text':out['parsed']['content']})
    selected.sort(key=lambda r:r['id'])
    save(ROOT/'speech-review-input.jsonl',selected)
