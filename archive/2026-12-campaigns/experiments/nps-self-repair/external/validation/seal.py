"""Preserve exact-time uncertainty; report two-option and exact normalization separately."""
import hashlib,json
from pathlib import Path
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-taskmaster-repairs-20261203/validation/early-readers'
def rows(f):return list(map(json.loads,(H/f).read_bytes().splitlines()))
inputs={r['id']:r for r in rows('method-input.jsonl')}
out=[];independent=[]
for k in rows('index.jsonl'):
    i=k['id'];p=inputs[i];rr=[]
    for m in ['sol','astra']:
        rec=json.loads((A/f'gpt-6.2-{m}-{i}.json').read_bytes());r=rec['record']
        assert all(t in ['agent_message','reasoning'] for t in rec['item_types'])
        rr.append(r);independent.append(dict(id=i,model=m,**r))
    a,b=rr; val=str(a['value']);src=int(a['source_turn']);unknown=bool(a.get('meridiem_unknown'))
    assert val==str(b['value']) and src==int(b['source_turn']) and unknown==bool(b.get('meridiem_unknown')) and not (a['ambiguous_target'] or b['ambiguous_target'])
    assert any(t['turn']==src and t['role']=='user' for t in p['turns'])
    if unknown:
        hr,minute=map(int,val.split(':'))
        possible=[s for s in p['candidates'] if int(s.split(':')[0])%12==hr%12 and int(s.split(':')[1])==minute]
    else:possible=[s for s in p['candidates'] if val==s]
    assert len(possible)==1
    supporting=[src]
    if k['phase']=='late' and k['direction']=='retain':
        supporting.append({1:14,15:2}[k['rank']])
    out.append(dict(id=i,parent=k['source'],phase=k['phase'],slot=p['slot'],direction=k['direction'],
                    value=None if unknown else val,wall_time=val if unknown else None,meridiem_unknown=unknown,
                    forced_value=possible[0],source_turn=src,latest_source=src,supporting_sources=sorted(supporting)))
for f,rs in [('scoring-key.jsonl',out),('independent.jsonl',independent)]:
    (H/f).write_text(''.join(json.dumps(r)+'\n' for r in rs))
print('exact',sum(r['value'] is not None for r in out),'forced',len(out))
