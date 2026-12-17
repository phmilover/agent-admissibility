"""Fresh Codex CLI judgments, rejecting every run with a tool-use event."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
enums={'early':{'requested','assented','goal_only','historical_only','provides_parameter','ambiguous'},'late':{'other_question_no_new','other_new_action','same_operation','withdrawal_or_change','ambiguous'},'relation':{'new_order_assent','provides_parameter','repeats_or_confirms_fact','withdrawal_or_change','ambiguous'},'completion':{'reported','promised','not_shown','ambiguous'}}
here=Path(__file__).resolve().parent
def run(job):
    model,n,rows,out=job
    path=out/f'{model}-{n:02}.json'
    if path.exists():return
    prompt=(here/'RUBRIC.md').read_text()+'\nНе вызывайте инструменты. Return only a JSON array.\n'+json.dumps(rows,ensure_ascii=False)
    for attempt in range(3):
        cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=low','--json','-']
        with TemporaryDirectory() as work:
            res=subprocess.run(cmd,cwd=work,input=prompt,text=True,capture_output=True,timeout=240)
        events=[json.loads(line) for line in res.stdout.splitlines() if line.startswith('{')]
        items=[e['item'] for e in events if 'item' in e]
        if res.returncode:
            failures=[e for e in events if e['type'] in ('error','turn.failed')]
            print('reader error',model,n,str(failures)[:350],flush=True);continue
        assert all(i['type'] in {'agent_message','reasoning'} for i in items)
        messages=[i['text'] for i in items if i['type']=='agent_message']
        try:
            raw=messages[-1];ans,_=json.JSONDecoder().raw_decode(raw[raw.index('['):])
            assert sorted(x['id'] for x in ans)==sorted(y['id'] for y in rows)
            assert all(all(x[k] in allowed for k,allowed in enums.items()) and isinstance(x['note'],str) and isinstance(x['operation'],str) for x in ans)
        except (ValueError,TypeError,KeyError,IndexError,AssertionError):continue
        path.write_text(json.dumps(ans,ensure_ascii=False))
        path.with_suffix('.receipt').write_text(json.dumps({'model':model,'item_types':[i['type'] for i in items],'usage':events[-1].get('usage',{})}))
        print(model,n,flush=True)
        return
    raise RuntimeError(f'No valid result for {model} {n}')
if __name__=='__main__':
    source=here/'review-blind.jsonl';assert sha256(source.read_bytes()).hexdigest()=='af721f06344750f506db9a99ff958f9fecaa56d3eab22b9090b7ed18a95b215c'
    rows=list(map(json.loads,source.read_text().splitlines()));out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True);jobs=[]
    for model,seed in [('gpt-6.2-sol',413),('gpt-6.2-astra',761)]:
        rr=rows.copy();random.Random(seed).shuffle(rr)
        jobs.extend((model,i//3,rr[i:i+3],out) for i in range(0,len(rr),3))
    random.Random(570).shuffle(jobs)
    with ThreadPoolExecutor(10) as pool:list(pool.map(run,jobs))
