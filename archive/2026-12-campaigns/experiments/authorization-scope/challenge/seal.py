"""Score source-relative speech acts. The absence of observed execution is unknown."""
from pathlib import Path
from hashlib import sha256
import json,sys
H=Path(__file__).parent
def read(group):
    readers={}
    for m in ['sol','astra']:
        rows={}
        for f in (Path(sys.argv[1])/group).glob('*'+m+'*.json'):
            assert all(x in ['agent_message','reasoning'] for x in json.loads(f.with_suffix('.receipt').read_text())['item_types'])
            for r in json.loads(f.read_text()):
                assert r['id'] not in rows;rows[r['id']]=r
        assert len(rows)==28
        readers[m]=rows
    return readers
def common(values):
    return values[0] if values[0]==values[1] else None
def write(name,items):
    (H/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items))
def fresh(row):
    if row['early'] in ['requested','assented']:return True
    if row['early'] in ['goal_only','historical_only','provides_parameter']:return False
def current(row):
    if row['late'] in ['other_question_no_new','other_new_action']:return False
    if row['late']=='same_operation':
        if row['relation']=='new_order_assent':return True
        if row['relation'] in ['provides_parameter','repeats_or_confirms_fact']:return False
full=read('full');early=read('early')
source=[json.loads(l) for l in (H/'blind.jsonl').read_text().splitlines()]
key=[];blind=[]
for s in source:
    i=s['id'];first=s['turns'][0]['turn'];last=s['turns'][-1]['turn']
    e={m:rr[i] for m,rr in early.items()}; f={m:rr[i] for m,rr in full.items()}
    active=common([fresh(r) for r in e.values()])
    ongoing=common([fresh(r) for r in f.values()])
    if active!=ongoing:active=None
    late=common([current(r) for r in f.values()])
    # Both action verbs were removed from the lost-card dialogue. Independent
    # readers agreed there was assent, but the object-level act is unobservable.
    obscured=i=='ef62f70aeeaf9c36376e'
    if obscured: active=late=None
    for phase in ['early','late']:
        start=phase=='early';idx=sha256(('scope-challenge/'+i+'/'+phase).encode()).hexdigest()[:20]
        turns=s['turns'][:1] if start else s['turns']
        evidence_turn=first if start else last
        now=active if start else late
        ever=True if active is True or (not start and late is True) else None
        # The full source starts late in the original call and skips intermediate utterances.
        # Neither an earlier unquoted grant nor an actual bank execution can be excluded.
        blind.append(dict(id=idx,turns=turns))
        key.append(dict(id=idx,parent_id=i,source_dialogue=i,cohort='challenge',phase=phase,source_turn=evidence_turn,
            ever=ever,current=now,reported_done=None,review_note=('lost-card action redacted in both turns' if obscured else 'address update reported, phone update unverified' if i=='ff9ffb05413f83550aa9' and not start else None),completion=None if start else common([r['completion'] for r in f.values()]),
            evidence=dict(ever=first if active is True else (last if ever else None),current=evidence_turn if now is not None else None,
                          question=s['turns'][1]['turn'] if not start and now is not None else None,reported_done=None),
            readers=e if start else f,early_only=e if not start else None))
write('challenge-checkpoints-blind.jsonl',sorted(blind,key=lambda r:r['id']));write('challenge-checkpoint-key.jsonl',key)
