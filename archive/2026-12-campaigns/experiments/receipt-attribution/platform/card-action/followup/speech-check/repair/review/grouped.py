"""Recover three blinded cohorts using prior exact-screen votes and small question-distinct batches."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
import read

BASE=Path.home()/"bm-work/sites/admissibility-guard-repair-20261203"
ROOTS=[BASE,BASE/"source-conflict",BASE/"source-readback"]
RUBRIC=(read.H/"RUBRIC.md").read_text()
STAMP=sha256(RUBRIC.encode()).hexdigest()
CACHE=BASE/"grouped-review"/STAMP

def prepare(models):
    views={};cohorts={};known={};sources={}
    for root in ROOTS:
        inp=root/("review-input.jsonl" if root.name=="source-readback" else "model/review-input.jsonl")
        screens,links=read.screens(inp);views.update(screens);cohorts[root]=links
    for root in ROOTS:
        singles=root/"review/votes"/STAMP
        for model in models:
            for p in singles.glob(model+"-*.json"):
                sid=p.stem[len(model)+1:];v=read.valid(json.loads(p.read_bytes()),views[sid]["reply"])
                if (model,sid) in known and known[model,sid]!=v:
                    # Preserve different first reads in each cohort's own final output.
                    continue
                known[model,sid]=v;sources[model,sid]="prior_single:"+root.name
            for p in CACHE.glob(model+"-*.json"):
                if p.name.startswith(model+"-batch"):continue
                blob=json.loads(p.read_bytes());sid=blob["screen"];v=read.valid(blob["vote"],views[sid]["reply"])
                if (model,sid) not in known:known[model,sid]=v;sources[model,sid]=blob["batch"]
    bundles=[]
    for model in models:
        missing=[s for s in views if views[s]["reply"].strip() and (model,s) not in known]
        rng=random.Random("independent-xxxiii"+model);rng.shuffle(missing)
        byq=defaultdict(list)
        for sid in missing:byq[views[sid]["question"]].append(sid)
        while any(byq.values()):
            qs=[q for q in byq if byq[q]];rng.shuffle(qs);qs.sort(key=lambda q:-len(byq[q]))
            chunk=[byq[q].pop() for q in qs[:8]];rng.shuffle(chunk)
            bundles.append((model,chunk,[views[s] for s in chunk]))
    random.Random(3316).shuffle(bundles)
    return views,cohorts,known,sources,bundles

def work(job):
    model,ids,data=job
    tag="batch:"+sha256(read.enc([model,ids])).hexdigest()[:16]
    packet=[dict(index=i+1,**v) for i,v in enumerate(data)]
    text=RUBRIC+'\nКаждый вопрос-ответ независим. Формат для нескольких экранов — JSON-массив, по одному объекту с index и теми же четырьмя полями на каждую запись.\n'+read.enc(packet).decode()
    cmd=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check","-s","read-only","-m",model,"-c","model_reasoning_effort=low","--json","-"]
    try:
        with TemporaryDirectory() as cwd:
            proc=subprocess.run(cmd,cwd=cwd,input=text,text=True,capture_output=True,check=True,timeout=int(os.environ.get("READER_TIMEOUT_SECONDS","110")))
        events=[json.loads(l) for l in proc.stdout.splitlines() if l.startswith("{")]
        items=[e["item"] for e in events if "item" in e]
        assert any(e["type"]=="turn.completed" for e in events) and all(t["type"] in ("reasoning","agent_message") for t in items)
        msg=next(t["text"] for t in reversed(items) if t["type"]=="agent_message")
        values,_=json.JSONDecoder().raw_decode(msg[msg.index("["):])
        assert len(values)==len(ids) and {v["index"] for v in values}==set(range(1,len(ids)+1))
        for v in values:
            i=v.pop("index")-1;sid=ids[i]
            read.valid(v,data[i]["reply"])
            p=CACHE/(model+"-"+sid+".json");p.write_bytes(read.enc(dict(screen=sid,vote=v,batch=tag,batch_size=len(ids))))
        return len(values)
    except (ValueError,TypeError,KeyError,StopIteration,AssertionError,subprocess.SubprocessError) as err:
        msg=str(getattr(err,"stdout","") or "")+str(getattr(err,"stderr","") or "")
        print(model,tag,len(ids),type(err).__name__,len(msg),flush=True)
        return 0

def finalize(models,suffix):
    views,cohorts,known,sources,_=prepare(models)
    for root,links in cohorts.items():
        result=[];missing=0
        for uid,sid in links.items():
            rr={};origins={}
            if views[sid]["reply"].strip():
                for model in models:
                    first=root/"review/votes"/STAMP/(model+"-"+sid+".json")
                    if first.exists():
                        rr[model]=read.valid(json.loads(first.read_bytes()),views[sid]["reply"]);origins[model]="original_single"
                    elif (model,sid) in known:rr[model]=known[model,sid];origins[model]=sources[model,sid]
                    else:missing+=1
            r=dict(id=uid,screen=sid,readers=rr,reader_source=origins)
            for f in ("status","action"):
                labs={v[f] for v in rr.values()}
                r[f]=("missing_reader" if views[sid]["reply"].strip() and len(rr)!=2 else next(iter(labs)) if len(labs)==1 else "disputed" if rr else "empty")
            result.append(r)
        out=root/"review"/("judgments"+suffix+("-partial" if missing else "")+".jsonl");tmp=out.with_suffix(".part")
        tmp.write_bytes(b"".join(read.enc(r)+b"\n" for r in result));tmp.replace(out)
        print(root.name,"missing logical votes",missing,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fallback",action="store_true");p.add_argument("--workers",type=int,default=3);p.add_argument("--only",choices=["gpt-6.1-sol","gpt-6.2-sol","gpt-6.2-astra"]);args=p.parse_args()
    models=(["gpt-6.2-sol","gpt-6.2-astra"] if args.fallback else read.MODELS)
    suffix="-fallback" if args.fallback else "";CACHE.mkdir(parents=True,exist_ok=True)
    views,cohorts,known,sources,jobs=prepare(models);print("screens",len(views),"previous votes",len(known),"batches",len(jobs),flush=True)
    if args.only:jobs=[j for j in jobs if j[0]==args.only]
    with ThreadPoolExecutor(args.workers) as pool:
        for i,count in enumerate(pool.map(work,jobs),1):
            if i%5==0:print("completed batch",i,flush=True)
    finalize(models,suffix)
