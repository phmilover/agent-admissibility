"""Blind early prefixes independently; send identical text with and without a slot hint."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random,subprocess
from tempfile import TemporaryDirectory
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-taskmaster-repairs-20261203/export'
rubric="""Read the numbered excerpt of a human role-play. No tools. What concrete value has the customer chosen by the last displayed user turn? If a named slot is provided, track that slot only. Otherwise list all genuinely viable distinct slots and corresponding values in the excerpt; primary is the one directly conveyed by the latest customer utterance if discernible. Explicitly acknowledge if the requested slot cannot be uniquely identified, even though several independent choices may be clear. Any positive acceptance may refer to a preceding agent turn; give the supporting customer's 1-based position. Distinguish an actual current selection from an offered option. Do not output personal values or storefront or place names; use [redacted]. Return only JSON object {slot:string, value:string or null, source_turn:integer or null, competing:[string], ambiguous_target:boolean,why:string}."""
def read(record):
    name,model,prompt=record
    out=A/'early-readers';out.mkdir(exist_ok=True)
    file=out/(model+'-'+name+'.json')
    if file.exists():return
    cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=low','--json','-']
    for attempt in range(3):
        try:
            with TemporaryDirectory() as work:
                p=subprocess.run(cmd,cwd=work,input=rubric+'\n'+json.dumps(prompt),text=True,capture_output=True,timeout=140,check=True)
            events=[json.loads(l) for l in p.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e]
            assert all(i['type'] in ['agent_message','reasoning'] for i in items)
            assert any(e['type']=='turn.completed' for e in events)
            txt=[i['text'] for i in items if i['type']=='agent_message'][-1]
            r,_=json.JSONDecoder().raw_decode(txt[txt.index('{'):]);assert isinstance(r['ambiguous_target'],bool) and isinstance(r['competing'],list)
            file.write_text(json.dumps({'model':model,'record':r,'item_types':[i['type'] for i in items]}));return
        except (ValueError,KeyError,IndexError,AssertionError,subprocess.SubprocessError):pass
    raise RuntimeError(name)
def main():
    source=A/'blind.jsonl';assert sha256(source.read_bytes()).hexdigest()=='5f58d6661da0cf57466726c2a30ee2fe621fe407929e0a7877211a86151c3c3a'
    early=A/'early-blind.jsonl';assert sha256(early.read_bytes()).hexdigest()=='e69ade0808cb728db2f378925fe8c32d507b0b9d6cb07e160cc5f91e0cb4ba3f'
    data={r['id']:r for r in map(json.loads,early.read_text().splitlines())}; jobs=[]
    own={r['id']:r for r in map(json.loads,(H/'reviewer.jsonl').read_text().splitlines())}
    for i,r in own.items():
        cut=r['prior_turn'];assert len(data[i]['turns'])==cut
        for view in ['bare','hint']:
            q=dict(turns=[dict(turn=j,**m) for j,m in enumerate(data[i]['turns'][:cut],1)])
            if view=='hint':q['slot']=r['slot']
            for model in ['gpt-6.2-sol','gpt-6.2-astra']:
                jobs.append((i+'-'+view,model,q))
    random.Random(199).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:list(pool.map(read,jobs))
if __name__=='__main__':main()
