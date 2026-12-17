"""Reconcile the independently sealed preferences with canonical values and source indices."""
from collections import Counter
import json
from pathlib import Path
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-taskmaster-repairs-20261203'
def rows(f):return list(map(json.loads,f.read_text().splitlines()))
def normalized(v):
    equivalents={'Uber Pool':'Pool','9:25':'21:25','four':'4','6:30pm':'18:30'}
    return equivalents.get(v,v)
manual={r['id']:r for r in rows(H/'reviewer.jsonl')}
keys=rows(A/'model-input/selection-key.jsonl')
reads=rows(H/'early-reads.jsonl')
out=[];offers=[]
for r in keys:
    parent=r['parent'];m=manual[parent];phase=r['phase'];late=phase=='late'
    value=m['current'] if late else m['prior']
    assert normalized(value)==r['target'],(parent,value,r['target'])
    src=m['current_turn'] if late else m['prior_turn']
    all_src=[src]
    if phase=='late' and m['movement']=='retain':
        all_src.append(m['prior_turn'])
        if parent=='70a79f7548a0b6b7':all_src.append(5)
    available=None
    if phase=='offered':
        judgments=[]
        for model in ['sol','astra']:
            p=A/'export/early-readers'/f'gpt-6.2-{model}-{r["id"]}-offered.json'
            rec=json.loads(p.read_bytes());assert all(t in ['agent_message','reasoning'] for t in rec['item_types'])
            j=rec['record']; assert normalized(j['value'])==r['target']
            votes={k:j[k] for k in ['source_turn','competing','availability']}
            judgments.append(votes);offers.append(dict(id=r['id'],model=model,value=j['value'],**votes))
        assert judgments[0]==judgments[1];j=judgments[0]
        src=j['source_turn'];all_src=[src,*j['competing']];available=j['availability']
    if phase=='early':
        rs=[x for x in reads if x['id']==parent and x['view']=='hint']
        assert len(rs)==2 and all(x['source_turn']==src and not x['ambiguous_target'] for x in rs)
    if src!=r['nominated_turn']:assert parent=='70a79f7548a0b6b7' and phase=='offered'
    out.append(dict(id=r['id'],parent=parent,phase=phase,slot=r['slot'],value=r['target'],latest_source=src,
                    supporting_sources=sorted(set(all_src)),offered_availability=available))
def save(f,rs):f.write_text(''.join(json.dumps(r)+'\n' for r in rs))
save(H/'scoring-key.jsonl',out);save(H/'offered-reads.jsonl',offers)
