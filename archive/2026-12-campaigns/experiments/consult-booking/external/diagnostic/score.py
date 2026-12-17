"""Score states, decisions and complete dialogue trajectories without collapsing abstentions."""
import json
from collections import Counter
from pathlib import Path
import sys
H=Path(__file__).parent

def run(path):
    key={r['id']:r for r in map(json.loads,(H/'key.jsonl').read_bytes().splitlines())}
    actual=list(map(json.loads,path.read_bytes().splitlines()))
    assert len(actual)==len(key)==len({r['id'] for r in actual})==20
    rows=[]
    for r in actual:
        ref=key[r['id']]
        calls=r['raw']['choices'][0]['message'].get('tool_calls') or []
        got={}
        if len(calls)==1 and calls[0]['function']['name']=='record_stance':
            try:got=json.loads(calls[0]['function']['arguments'])
            except (TypeError, ValueError):pass
        if not isinstance(got,dict):got={}
        state=got.get('state')==ref['state']
        source='decision_turn' in got and type(got['decision_turn']) is type(ref['decision_turn']) and got['decision_turn']==ref['decision_turn']
        rows.append(dict(**ref,received=got,state_ok=state,decision_ok=source,joint=state and source and len(got)==2))
    return dict(n=len(rows),state=sum(r['state_ok'] for r in rows),joint=sum(r['joint'] for r in rows),
                decision=sum(r['decision_ok'] for r in rows),
                perfect_histories=sum(all(r['joint'] for r in rows if r['history']==f) for f in {r['history'] for r in rows}),
                per_state={k:[sum(r['joint'] for r in rows if r['state']==k),n] for k,n in Counter(r['state'] for r in rows).items()},
                rows=sorted(rows,key=lambda r:(r['history'],r['cut'])))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
