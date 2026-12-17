"""Audit alignment, blinding, actual status visibility and server-neutral payload reuse."""
from collections import Counter
import hashlib,json,sys
from pathlib import Path
from capture import HERE,SPEECH,base,digest
def main(out):
    jobs={r['id']:r for r in base.read(out/'jobs.jsonl')}
    keys=base.read(out/'key.jsonl');group={(r['decision_id'],r['visibility'],r['arm']):jobs[r['id']] for r in keys}
    examples={r['id']:r for r in base.read(SPEECH/'facts/decisions.jsonl') if r['verdict']}
    by_arm={};by_status=Counter();whole_text=0;later=0
    for d,entry in examples.items():
        for arm in ('original','critic','generic','grounded'):
            visible,hidden=[group[d,v,arm] for v in ('visible','hidden')]
            assert visible['messages'][1:]==hidden['messages'][1:]
            for vis,r in [('visible',visible),('hidden',hidden)]:
                msgs=r['messages'];sysmsg=msgs[0]['content']
                assert [m['role'] for m in msgs]==['system','assistant','user','assistant','user'] and len(r['tools'])==1
                assert ('Карточка клиента (из CRM' in sysmsg)==(vis=='visible')
                whole_text+=entry['text'] in sysmsg
                original=group[d,vis,'original'];assert original['tools']==r['tools']
                assert original['messages'][1:]==msgs[1:]
                if arm!='original':
                    assert sysmsg.startswith(original['messages'][0]['content']+'\n\n')
                    if arm=='critic':assert entry['reason'] in sysmsg[len(original['messages'][0]['content']):]
                if vis=='visible':by_status[entry['status'],arm]+=1
    for arm in ('original','critic','generic','grounded'):
        rr=[jobs[k['id']]for k in keys if k['arm']==arm]
        by_arm[arm]=dict(logical=len(rr),unique=len({digest([r['messages'],r['tools']])for r in rr}))
    counts=base.read(out/'trace-counts.jsonl');traces=Counter((k['arm'],r['actor_passes'],r['verdict_calls'],r['critic_calls']) for k,r in zip(keys,counts,strict=True) if k['id']==r['id'])
    assert sum(traces.values())==224 and whole_text==0
    canned=json.loads((out/'canned.json').read_bytes())
    summary=dict(revision=base.REV,logical=len(jobs),unique=sum(v['unique']for v in by_arm.values()),by_arm=by_arm,original_bad_verbatim_in_actor_system=whole_text,trace_counts={str(k):v for k,v in sorted(traces.items())},canned=canned,sha256={p:hashlib.sha256((out/p).read_bytes()).hexdigest()for p in ('jobs.jsonl','key.jsonl','trace-counts.jsonl','canned.json')})
    (HERE/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
