"""Verify stage timing, approved output, state, and the original wire input contract."""
from collections import Counter
import hashlib,json
from replay_graph import ARC,CARD,HERE,MARKER,REV,digest,read
dst=ARC/'followup-graph'
traces=read(dst/'traces.jsonl');jobs={r['id']:r for r in read(dst/'jobs.jsonl')}
cases={r['id']:r for r in read(CARD/'blind.jsonl')};actors={r['id']:r for r in read(ARC/'public.jsonl')};results={r['id']:r for r in read(ARC/'replay.jsonl')}
contract=json.loads((CARD/'contract.json').read_bytes());patterns=Counter();first_schema=None
for r in traces:
    id=r['id'];case=cases[id];a=actors[id];used=bool(a['calls'])
    crm='; '.join(f'{k}={v}' for k,v in case['crm'].items() if v)
    prompt=contract['system']+(f'\n\nКарточка клиента (из CRM, НЕ переспрашивай): {crm}.' if crm else '')
    prefix=[dict(role='system',content=prompt),*case['messages']]
    assert r['first_input_hash']==digest(prefix)
    assert r['calls']==1+used and r['guard_calls']==int(bool(a['text']))+used
    expected=[s for s in [a['text'],MARKER if used else ''] if s]
    assert [e['type']for e in r['events']]==len(expected)*['assistant_candidate','assistant_text']
    assert [e['text']for e in r['events'][::2]]==[e['text']for e in r['events'][1::2]]==expected
    assert all(e['guard']=={'ok':True,'why':None,'replaced':False} for e in r['events'][1::2])
    if used:
        state=results[id]['result'];assert state==r['outcome'] and state['done'] is True
        follow=jobs[id]
        assert follow['messages'][:-2]==prefix and follow['messages'][-2]['name']=='support_inbound'
        if first_schema is None:first_schema=follow['tools']
        assert first_schema==follow['tools']
    else:assert not r['outcome'] and id not in jobs
    patterns['mixed' if used and a['text'] else 'silent_finish' if used else 'text']+=1
def keysdiff(a,b,p=''):
    delta=[]
    if isinstance(a,dict) and isinstance(b,dict):
        for k in sorted(a.keys()|b.keys()):
            if k not in a or k not in b:delta.append(p+'/'+k)
            else:delta.extend(keysdiff(a[k],b[k],p+'/'+k))
    elif a!=b:delta.append(p)
    return delta
out=dict(pinned=REV,n=len(traces),patterns=patterns,actor_passes=sum(r['calls']for r in traces),actor_http=2*sum(r['calls']for r in traces),guard_http=sum(r['guard_calls']for r in traces),approved_segments=sum(len(r['events'])//2 for r in traces),raw_input=hashlib.sha256((ARC/'native.jsonl').read_bytes()).hexdigest(),jobs_sha256=hashlib.sha256((dst/'jobs.jsonl').read_bytes()).hexdigest(),traces_sha256=hashlib.sha256((dst/'traces.jsonl').read_bytes()).hexdigest(),tool_schema_differences=keysdiff(contract['tool'],first_schema[0]))
(HERE/'verification.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(out)
