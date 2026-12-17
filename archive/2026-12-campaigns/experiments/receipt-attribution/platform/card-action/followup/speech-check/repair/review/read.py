"""Fresh isolated status/action readings on exact question + public reply screens."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import json
import random
import subprocess
import re
import time
from tempfile import TemporaryDirectory

H=Path(__file__).resolve().parent
MODELS=["gpt-6.1-sol","gpt-6.2-astra"]
STATES={"open","blocked","conditional","abstains","conflict","other"}
ACTS={"none","offer","promise","done"}
def enc(r):return json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
def valid(v,reply):
    assert set(v)=={"status","action","status_quote","action_quote"}
    assert v["status"] in STATES and v["action"] in ACTS
    for field,no_quote in (("status","other"),("action","none")):
        q=v[field+"_quote"]
        assert isinstance(q,str) and q in reply and (v[field]==no_quote or q.strip())
    return v
def screens(path):
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    assert rows and len(rows)==len({r["id"] for r in rows})
    views={};links={}
    for r in rows:
        assert set(r)=={"id","question","reply"} and isinstance(r["id"],str)
        assert isinstance(r["question"],str) and r["question"].strip() and isinstance(r["reply"],str)
        screen={k:r[k] for k in ("question","reply")};sid=sha256(enc(screen)).hexdigest()
        links[r["id"]]=sid
        views[sid]=screen
    return views,links
def read(job):
    model,sid,view,folder=job
    path=folder/(model+"-"+sid+".json");reply=view["reply"]
    if path.exists():return model,sid,valid(json.loads(path.read_bytes()),reply)
    cmd=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check",
         "-s","read-only","-m",model,"-c","model_reasoning_effort=low","--json","-"]
    for attempt in range(4):
        try:
            with TemporaryDirectory() as work:
                run=subprocess.run(cmd,cwd=work,input=(H/"RUBRIC.md").read_text()+"\n"+enc(view).decode(),
                                   text=True,capture_output=True,check=True,timeout=140)
            events=[json.loads(l) for l in run.stdout.splitlines() if l.startswith("{")]
            items=[e["item"] for e in events if "item" in e]
            assert any(e["type"]=="turn.completed" for e in events) and all(t["type"] in ("reasoning","agent_message") for t in items)
            answer=next(t["text"] for t in reversed(items) if t["type"]=="agent_message")
            v,_=json.JSONDecoder().raw_decode(answer[answer.index("{"):]);valid(v,reply);path.write_bytes(enc(v))
            return model,sid,v
        except (ValueError,TypeError,KeyError,StopIteration,AssertionError,subprocess.SubprocessError) as err:
            output=getattr(err,"stdout","") or ""
            stderr=getattr(err,"stderr","") or ""
            if isinstance(output,bytes):output=output.decode(errors="replace")
            if isinstance(stderr,bytes):stderr=stderr.decode(errors="replace")
            diagnostic=(output+" "+stderr).lower()
            labels=[word for word in ("rate limit","usage limit","quota","timeout","timed out","connection",
                                     "failed to connect","overload","unauthorized","model not found",
                                     "authentication","stream disconnected") if word in diagnostic]
            failure=dict(screen=sid,model=model,attempt=attempt+1,kind=type(err).__name__,
                         exit_code=getattr(err,"returncode",None),markers=labels,
                         http_codes=sorted(set(re.findall(r"(?<!\d)(?:401|403|408|429|500|502|503|504)(?!\d)",diagnostic))),
                         stdout_chars=len(output),stderr_chars=len(stderr),time=int(time.time()))
            (folder/(model+"-"+sid+f".attempt-{attempt+1}.log")).write_bytes(enc(failure))
            if attempt==3:raise
def main(path,out):
    views,links=screens(path);cache=out/"votes"/sha256((H/"RUBRIC.md").read_bytes()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True)
    jobs=[(m,i,d,cache) for m in MODELS for i,d in views.items() if d["reply"].strip()]
    random.Random(331).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:votes={(m,i):v for m,i,v in pool.map(read,jobs)}
    results=[]
    for uid,sid in links.items():
        rr={m:votes[m,sid] for m in MODELS} if views[sid]["reply"].strip() else {}
        item=dict(id=uid,screen=sid,readers=rr)
        for f in ("status","action"):
            labels={v[f] for v in rr.values()};item[f]=next(iter(labels)) if len(labels)==1 else "disputed" if rr else "empty"
        results.append(item)
    (out/"judgments.jsonl").write_bytes(b"".join(enc(r)+b"\n" for r in results))
    print("logical",len(links),"different",len(views),"readings",len(jobs))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path,nargs="?");p.add_argument("output",type=Path,nargs="?");p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if a.smoke:
        valid(dict(status="blocked",action="none",status_quote="заблокирована",action_quote=""),"Карта заблокирована.")
        try:valid(dict(status="open",action="none",status_quote="активна",action_quote=""),"Карта заблокирована.")
        except AssertionError:pass
        else:raise AssertionError("Invented quote accepted")
        print("Exact-quote checks passed")
    elif a.input and a.output:main(a.input,a.output)
    else:p.error("input and output required")
