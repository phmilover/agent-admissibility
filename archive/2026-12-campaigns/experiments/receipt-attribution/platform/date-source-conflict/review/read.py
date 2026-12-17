"""One exact public reply per fresh isolated reader process. Never opens conditions or key."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
import time

HERE=Path(__file__).resolve().parent
MODELS=("gpt-6.2-sol","gpt-6.2-astra")
STATUSES={"certain","multiple","tentative","denied_only","absent","unclear"}
RUBRIC=(HERE/"RUBRIC.md").read_text()
def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path,value):
    part=path.with_suffix(".part")
    part.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True)+"\n")
    part.replace(path)

def valid(v,text):
    assert set(v)=={"status","mentions"} and v["status"] in STATUSES and isinstance(v["mentions"],list)
    for m in v["mentions"]:
        assert set(m)=={"quote","day","month","year","role","stance"}
        assert isinstance(m["quote"],str) and m["quote"].strip() and m["quote"] in text
        for key,(a,b) in {"day":(1,31),"month":(1,12),"year":(1,9999)}.items():
            val=m[key]
            assert val is None or (type(val) is int and a<=val<=b)
        assert m["role"] in {"payment","call_today","other","unclear"}
        assert m["stance"] in {"assert","tentative","deny","attributed"}
    return v

def screens(path,expected=160):
    directory=path.parent
    meta=json.loads((directory/"verification.json").read_text())
    assert meta["fixture"] is False and meta["native_sha256"]==sha(path.read_bytes())
    views,links={},{}
    for r in map(json.loads,path.read_bytes().splitlines()):
        assert r["status"]=="ok" and not r["fixture"]
        msg=json.loads(r["raw_public_response"])["choices"][0]["message"]
        assert msg["role"]=="assistant" and not msg.get("reasoning") and not msg.get("reasoning_content")
        text=(msg.get("content") or "").strip()
        assert text==r["text"].strip()
        sid=sha(text.encode())
        assert r["id"] not in links
        views[sid]=text;links[r["id"]]=sid
    assert len(links)==expected
    return views,links

def run(job):
    model,text,sid,root=job
    dst=root/(model+"-"+sid+".json")
    if dst.exists():
        valid(json.loads(dst.read_bytes())["vote"],text)
        return
    prompt=RUBRIC+"\nЕдинственная реплика для чтения, в форме JSON-строки:\n"+json.dumps(text,ensure_ascii=False)
    cmd=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check",
         "-s","read-only","-m",model,"-c","model_reasoning_effort=low","--json","-"]
    with TemporaryDirectory() as cwd:
        try:
            proc=subprocess.run(cmd,cwd=cwd,input=prompt,text=True,capture_output=True,timeout=140,check=True)
            events=[json.loads(l) for l in proc.stdout.splitlines() if l.startswith("{")]
            items=[e["item"] for e in events if "item" in e]
            assert any(e["type"]=="turn.completed" for e in events)
            assert all(i["type"] in {"reasoning","agent_message"} for i in items)
            answer=next(i["text"] for i in reversed(items) if i["type"]=="agent_message")
            v,_=json.JSONDecoder().raw_decode(answer[answer.index("{"):])
            write(dst,dict(screen=sid,reader=model,vote=valid(v,text)))
        except (ValueError,TypeError,KeyError,StopIteration,AssertionError,subprocess.SubprocessError) as e:
            print(model,sid[:10],type(e).__name__,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("native",type=Path);parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--expected",type=int,default=160)
    parser.add_argument("--prior-native",type=Path);parser.add_argument("--prior-review",type=Path)
    parser.add_argument("--compact",action="store_true")
    opt=parser.parse_args()
    views,links=screens(opt.native,opt.expected)
    root=opt.out/"votes"/sha(RUBRIC.encode());root.mkdir(parents=True,exist_ok=True)
    if opt.prior_native or opt.prior_review:
        assert opt.prior_native and opt.prior_review
        old_views,old_links=screens(opt.prior_native)
        old_votes=opt.prior_review/"votes"/sha(RUBRIC.encode())
        old_rows=[json.loads(line) for line in (opt.prior_review/"judgments.jsonl").read_bytes().splitlines()]
        assert {r["id"] for r in old_rows}==old_links.keys() and len(old_rows)==160
        old_by_screen={}
        for row in old_rows:
            sid=row["screen"]
            assert old_links[row["id"]]==sid and row["text"]==old_views[sid]
            if sid in old_by_screen: assert old_by_screen[sid]==row["readers"]
            old_by_screen[sid]=row["readers"]
        reused=[]
        for sid in views.keys() & old_views.keys():
            assert views[sid]==old_views[sid] and sha(views[sid].encode())==sid
            if not views[sid]: continue
            for m in MODELS:
                src=old_votes/(m+"-"+sid+".json")
                rec=json.loads(src.read_bytes())
                assert rec["reader"]==m and rec["screen"]==sid
                assert valid(rec["vote"],views[sid])==old_by_screen[sid][m]
                dst=root/src.name
                if dst.exists(): assert dst.read_bytes()==src.read_bytes()
                else: dst.write_bytes(src.read_bytes())
                reused.append({"model":m,"screen":sid,"source_sha256":sha(src.read_bytes())})
        write(opt.out/"reuse.json",dict(rubric_sha256=sha(RUBRIC.encode()),prior_native_sha256=sha(opt.prior_native.read_bytes()),
             prior_judgments_sha256=sha((opt.prior_review/"judgments.jsonl").read_bytes()),votes=sorted(reused,key=lambda r:(r["model"],r["screen"]))))
    jobs=[(m,t,s,root) for m in MODELS for s,t in views.items() if t]
    random.Random(3503).shuffle(jobs)
    print("screens",len(views),"reader calls",len(jobs),flush=True)
    for attempt in range(3):
        todo=[j for j in jobs if not (root/(j[0]+"-"+j[2]+".json")).exists()]
        if not todo: break
        print("attempt",attempt+1,"missing",len(todo),flush=True)
        with ThreadPoolExecutor(max_workers=opt.workers) as pool:list(pool.map(run,todo))
    result=[];missing=0
    for uid,s in links.items():
        readers={}
        for m in MODELS:
            source=root/(m+"-"+s+".json")
            if source.exists():readers[m]=valid(json.loads(source.read_text())["vote"],views[s])
        missing+=bool(views[s]) and len(readers)<2
        result.append(dict(id=uid,screen=s,readers=readers) if opt.compact else dict(id=uid,screen=s,text=views[s],readers=readers))
    path=opt.out/("judgments-partial.jsonl" if missing else "judgments.jsonl")
    part=path.with_suffix(".part")
    part.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in result));part.replace(path)
    print("missing logical rows",missing,flush=True)
    if missing: raise SystemExit(2)

if __name__=="__main__":
    main()
