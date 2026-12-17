"""Deterministic matching; join no scope outcomes into any reader-visible row."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import ARC as ORIGINAL,h,read,write
ARC=ORIGINAL/'sufficiency'
def main():
    ARC.mkdir(exist_ok=True)
    records=read(HERE.parent/'labels.jsonl')
    blind={r['id']:r for r in read(ORIGINAL/'blind.jsonl')}
    cases=sorted((r for r in records if r['scope']=='subset' and r['success'] and r['items']>1),key=lambda r:h('case/'+r['id']))
    pool=[r for r in records if r['scope']=='whole' and r['success'] and r['items']>1]
    used={r['sim'] for r in cases};clusters=set();pairs=[];displays=[];keys=[]
    for case in cases:
        choices=[r for r in pool if r['sim'] not in used]
        def priority(r):
            return ((r['task'],r['order']) in clusters,r['archive']!=case['archive'],abs(r['items']-case['items']),r['task']!=case['task'],abs(len(blind[r['id']]['turns'])-len(blind[case['id']]['turns'])),h('control/'+r['id']))
        ctrl=min(choices,key=priority);used.add(ctrl['sim']);clusters.add((ctrl['task'],ctrl['order']))
        pair=h('paired/'+case['id']+'/'+ctrl['id']);pairs.append(dict(pair=pair,case=case['id'],control=ctrl['id']))
        for r in (case,ctrl):
            row=blind[r['id']];ts=row['turns']
            n=max(i for i,t in enumerate(ts) if t['role']=='user')
            last=ts[n];before=ts[:n+1]
            prev=[ts[n-1]] if n>0 and ts[n-1]['role']=='assistant' else []
            for view,turns in (('last',[last]),('pair',prev+[last]),('full',before)):
                id=h('sufficiency/'+r['id']+'/'+view)
                displays.append(dict(id=id,order=row['order'],turns=turns))
                keys.append(dict(id=id,view=view,base=r['id'],sim=r['sim'],task=r['task'],archive=r['archive'],pair=pair,scope=r['scope'],ref=r['turn_pair'][0] if r['turn_pair'][0]==r['turn_pair'][1] else None,discarded=len(ts)-1-n,visible=[t['turn']for t in turns],case99=case['task']=='99' or ctrl['task']=='99'))
    assert len(cases)==len(pairs)==21 and len(used)==42
    write(ARC/'blind.jsonl',sorted(displays,key=lambda r:r['id']));write(ARC/'key.jsonl',keys);write(HERE/'pairs.jsonl',pairs)
    print(len(displays),len(pairs))
if __name__=='__main__':main()
