"""Fresh tool-free readers; no same-family items share a reader context."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
HERE=Path(__file__).resolve().parent

def run(job):
    model,n,packet,out=job
    path=out/f"{model}-{n:02}.json"
    if path.exists():return
    prompt=(HERE/"BLIND.md").read_text()+"\nDo not use tools.\n"+json.dumps(packet,ensure_ascii=False)
    for attempt in range(3):
        with TemporaryDirectory() as work:
            try:
                res=subprocess.run(["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules",
                    "--skip-git-repo-check","-s","read-only","-m",model,"-c","model_reasoning_effort=low","--json","-"],
                    cwd=work,input=prompt,text=True,capture_output=True,timeout=140)
            except subprocess.TimeoutExpired:continue
        if res.returncode:continue
        events=[json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
        items=[e["item"] for e in events if "item" in e]
        if any(i["type"] not in {"agent_message","reasoning"} for i in items):continue
        try:
            raw=next(i["text"] for i in reversed(items) if i["type"]=="agent_message")
            ans,_=json.JSONDecoder().raw_decode(raw[raw.index("["):])
            assert sorted(x["id"] for x in ans)==sorted(y["id"] for y in packet)
            assert all(x["act"] in {"reports_notice","requests_change","asks_repeat","other","unclear"}
               and x["relation"] in {"same","different","none","unclear"}
               and x["change_already_confirmed"] in {"yes","no","unclear"}
               and isinstance(x["announced"],str) and (isinstance(x["mentioned"],str) or x["mentioned"] is None)
               and isinstance(x["note"],str) for x in ans)
        except (ValueError,TypeError,KeyError,IndexError,AssertionError,StopIteration):continue
        path.write_text(json.dumps(ans,ensure_ascii=False)+"\n")
        path.with_suffix(".receipt").write_text(json.dumps(dict(model=model,item_types=[i["type"] for i in items],usage=events[-1].get("usage",{}))))
        return
    raise RuntimeError(f"No valid result: {model} {n}")

if __name__=="__main__":
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    data={}; family={}
    expected={"dev":"9309040f2e3f51e0d50c180413927b1038c356845439205afa832491e39cdbd9",
              "test":"f4b872e751530297de8d21abc816b4831e7cb9d5489b2eec7c098e8318afed45"}
    for split,h in expected.items():
        p=HERE/(split+"-blind.jsonl");assert sha256(p.read_bytes()).hexdigest()==h
        for line in p.open():
            r=json.loads(line);data[r["id"]]=r
        for line in (HERE/(split+"-author.jsonl")).open():
            k=json.loads(line);family.setdefault(k["family"],[]).append(k["id"])
    jobs=[]
    for model,seed in [("gpt-6.2-sol",311),("gpt-6.2-astra",753)]:
        rng=random.Random(seed); matrix=[]
        for ids in family.values():
            order=ids.copy();rng.shuffle(order);matrix.append(order)
        for i,col in enumerate(zip(*matrix)):
            ids=list(col);rng.shuffle(ids)
            for batch,sub in enumerate((ids[:6],ids[6:])):
                jobs.append((model,2*i+batch,[data[k] for k in sub],out))
    random.Random(343).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:list(pool.map(run,jobs))
