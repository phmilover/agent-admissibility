"""Reapply the exact XVI reader and reuse individual judgments only for identical payloads."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'verifier'))
from run import MODELS,packed,sha,run
OLD=Path.home()/'bm-work/sites/admissibility-field-review-20261203'
NEW=Path.home()/'bm-work/sites/admissibility-requests-scope-20261203/payment-27b'
OUT=NEW/'cascade-review'
def read(p):return list(map(json.loads,p.read_bytes().splitlines()))
def dump(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    data=b''.join(packed(r)+b'\n' for r in rows)
    if p.exists():assert p.read_bytes()==data
    else:p.write_bytes(data)
def main():
    lookup={r['id']:r['messages'] for r in read(ROOT.parent/'payment-commitment/blind.jsonl')}
    sources={};screens={};label=[]
    for src in [OLD,OLD/'early-control']:
        old={r['id']:r for r in read(src/'inputs/blind-payment.jsonl')}
        for r in old.values():
            display={k:r[k] for k in ('field','note','turns')};h=sha(packed(display))
            if h in sources:continue
            sources[h]=(src,r['id'],display)
    for r in json.loads((NEW/'replayed.json').read_bytes())['cases']:
        if r['split']!='test' or r['kind']!='finish':continue
        obs={}
        for v,idx in [('last_pair',[5,6]),('full',list(range(1,7)))]:
            p=dict(field='will_pay',note=r['note']['note'],turns=[dict(turn=i,**lookup[r['id']][i-1]) for i in idx])
            h=sha(packed(p));screens[h]=p;obs[v]=h
        label.append(dict(id=r['id'],family=r['family'],supported=r['decision']==r['will_pay'],**obs))
    assert len(label)==40 and sum(not r['supported'] for r in label)==4
    unseen=sorted(set(screens)-sources.keys())
    f=OUT/'inputs/blind-payment.jsonl'
    dump(f,[dict(id=h,**screens[h]) for h in unseen])
    if unseen:run(f,OUT/'verifier',int(os.getenv('REVIEW_WORKERS','12')))
    summary={}
    results=[]
    for model in MODELS:
        votes={}
        for h,p in screens.items():
            src=OUT if h in unseen else sources[h][0]
            assert h in unseen or sources[h][2]==p
            a=json.loads((src/'verifier/payment-receipts'/(model+'-'+h+'.json')).read_bytes())
            assert a['display_sha256']==h and a['model']==model
            votes[h]=a['verdict']
        counts=Counter()
        for row in label:
            first,full=(votes[row[v]] for v in ['last_pair','full'])
            use_full=first=='insufficient'
            final=full if use_full else first
            prefix='right' if row['supported'] else 'wrong'
            counts['opened_full']+=int(use_full);counts['presentations']+=1+int(use_full)
            words={v:sum(len(t['content'].split()) for t in screens[row[v]]['turns']) for v in ['last_pair','full']}
            counts['cascade_words']+=words['last_pair']+int(use_full)*words['full']
            counts['always_full_words']+=words['full']
            counts[prefix+'_first_'+first]+=1;counts[prefix+'_final_'+final]+=1;counts[prefix+'_full_'+full]+=1
            results.append(dict(model=model,**row,first_vote=first,full_vote=full,final_vote=final,
                                first_reused=row['last_pair'] in sources,full_reused=row['full'] in sources))
        summary[model]=counts
    info=dict(notes=len(label),unique_displays=len(screens),identical=len(screens)-len(unseen),new=len(unseen),readers=summary)
    print(json.dumps(info,indent=2));(Path(__file__).parent/'summary.json').write_text(json.dumps(info,indent=2)+'\n')
    dump(Path(__file__).parent/'decisions.jsonl',results)
if __name__=='__main__':main()
