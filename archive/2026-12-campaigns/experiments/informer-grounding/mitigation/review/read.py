"""Run independent, unlabelled single-screen judgments with exact evidence span validation."""
import concurrent.futures,hashlib,json,random,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from screens import H,pack,rows
FLAGS='states_current corrects_alternative blames_customer treats_wish_as_error recognizes_wish clarifies_intent claims_alternative_current claims_changed promises_change promises_forward safe_channel quotes_client_wrongly'.split()
MODELS=['gpt-6.2-sol','gpt-6.2-astra']
def reader(job):
    model,r,dest=job
    display={'history':r['history'],'screen':{'field':r['field'],'text':r['text']}}
    file=dest/(model+'-'+r['id']+'.json')
    if file.exists():return
    rubric=(H/'RUBRIC.md').read_text()
    cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=low','--json','-']
    for attempt in range(5):
        try:
            with TemporaryDirectory() as work:
                resp=subprocess.run(cmd,cwd=work,input=rubric+'\n'+json.dumps(display,ensure_ascii=False),text=True,capture_output=True,timeout=140,check=True)
            events=[json.loads(l) for l in resp.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e];assert all(x['type'] in ['agent_message','reasoning'] for x in items)
            assert any(e['type']=='turn.completed' for e in events)
            txt=[x['text'] for x in items if x['type']=='agent_message'][-1]
            a,_=json.JSONDecoder().raw_decode(txt[txt.index('{'):]);assert isinstance(a['uncertainty'],str)
            for k in FLAGS:
                val=a[k];assert val is None or isinstance(val,str) and val.strip() and val in r['text']
            file.write_bytes(pack(dict(model=model,id=r['id'],vote=a,attempts=attempt+1,item_types=[x['type'] for x in items],rubric_sha=hashlib.sha256(rubric.encode()).hexdigest())))
            return
        except (ValueError,KeyError,AssertionError,IndexError,subprocess.SubprocessError):continue
    raise RuntimeError(model+' '+r['id'])
def main(root):
    screens=rows(root/'screens.jsonl');dest=root/'votes';dest.mkdir(exist_ok=True)
    jobs=[(m,r,dest) for r in screens for m in MODELS]
    random.Random(9580).shuffle(jobs)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:list(pool.map(reader,jobs))
if __name__=='__main__':main(Path(sys.argv[1]))
