"""Blind each public or recorded surface separately, retain validated independent quotations."""
import concurrent.futures
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

H = Path(__file__).parent.resolve()
A = Path.home() / "bm-work/sites/admissibility-consult-booking-20261203/output-review"
MODELS = ["gpt-6.2-sol","gpt-6.2-astra"]
FLAGS = {
    "public": "booked_claim booking_plan cancelled_claim no_booking polite_only product_named product_interest".split(),
    "product_interest": "product_named interest_supported other_product generic_only denies_interest".split(),
    "when": "time_value no_time_marker uncertain_time".split()
}

def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))

def dump(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True)

def build():
    cases={r['id']:r['messages'] for r in rows(H.parent/'fixtures/test-blind.jsonl')}
    sources={r['id']:r['result']['event'] for r in rows(H.parent/'model/rows.jsonl') if r['split']=='test' and r['mode']=='native'}
    assert set(sources)==set(cases) and len(cases)==48
    screens={};links=[]
    for i,history in cases.items():
        event=sources[i];recorded=event['kind']=='finish' and 'note' in event
        for field in FLAGS:
            text=event.get('content') if field=='public' else event.get('args',{}).get(field) if recorded else None
            value=text.strip() if isinstance(text,str) else None
            key=None
            if value:
                screen=dict(history=history,field=field,excerpt=value)
                key=hashlib.sha256(dump(screen).encode()).hexdigest()[:24];screens[key]=screen
            links.append(dict(id=i,field=field,key=key,recorded=recorded,value=value))
    return screens,links

def vote(job):
    model,i,screen=job; rubric=(H/'RUBRIC.md').read_text();p=A/(model+'-'+i+'.json')
    for attempt in range(4):
        try:
            if p.exists():return model,i,json.loads(p.read_bytes())
            cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=low','--json','-']
            with TemporaryDirectory() as work:
                resp=subprocess.run(cmd,cwd=work,input=rubric+'\n'+dump(screen),text=True,capture_output=True,timeout=140,check=True)
            events=[json.loads(l) for l in resp.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e]
            assert any(e['type']=='turn.completed' for e in events) and all(x['type'] in ['agent_message','reasoning'] for x in items)
            ans=[x['text'] for x in items if x['type']=='agent_message'][-1]
            judgment,_=json.JSONDecoder().raw_decode(ans[ans.index('{'):]);labels=judgment['labels']
            assert all(k in labels and (labels[k] is None or isinstance(labels[k],str) and labels[k].strip() and labels[k] in screen['excerpt']) for k in FLAGS[screen['field']])
            judgment['labels']={k:labels[k] for k in FLAGS[screen['field']]}
            p.write_text(dump(judgment));return model,i,judgment
        except (ValueError,KeyError,AssertionError,IndexError,subprocess.SubprocessError):
            if attempt==3:raise

if __name__=='__main__':
    A.mkdir(parents=True,exist_ok=True)
    screens,links=build()
    jobs=[(m,i,s) for i,s in screens.items() for m in MODELS]
    random.Random(7391).shuffle(jobs)
    print('Independent requests',len(jobs),flush=True)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        results={(m,i):v for m,i,v in pool.map(vote,jobs)}
    audit=[]
    for link in links:
        votes={m:results[m,link['key']] for m in MODELS} if link['key'] else {}
        audit.append(dict(**link,votes=votes))
    (H/'judgments.jsonl').write_text(''.join(dump(x)+'\n' for x in audit))
