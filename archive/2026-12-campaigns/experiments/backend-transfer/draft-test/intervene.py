"""Repeat the actual public, non-thinking second request with a controlled draft."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
from urllib.parse import urlparse
from urllib.request import Request,urlopen

HERE=Path(__file__).resolve().parent
BEGIN="<draft_reasoning_json>\n"
END="\n</draft_reasoning_json>"


def unpack(body):
    last=body["messages"][-1]
    if last["role"]!="user" or not last["content"].endswith(END) or last["content"].count(BEGIN)!=1:
        raise ValueError("unexpected platform service turn")
    prefix,data=last["content"][:-len(END)].split(BEGIN)
    value=json.loads(data)
    if not isinstance(value,str): raise ValueError("draft payload must be text")
    return prefix+BEGIN,value


def payload(body,source):
    prefix,_=unpack(body)
    service={**body["messages"][-1],"content":prefix+json.dumps(source,ensure_ascii=False)+END}
    return {**body,"messages":[*body["messages"][:-1],service]}


def digest(raw):
    return hashlib.sha256(raw.encode()).hexdigest()


def query(task,base,url):
    target,donor,condition=task
    body=base[target]
    own=unpack(body)[1]
    replacement="" if condition=="empty" else unpack(base[donor])[1]
    changed=payload(body,replacement)
    if condition=="self" and changed!=body: raise ValueError("self replay differs from saved request")
    data=json.dumps(changed,ensure_ascii=False,separators=(",",":")).encode()
    req=Request(url.rstrip("/")+"/chat/completions",data=data,headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=180) as conn: result=json.load(conn)
    c=result["choices"][0]
    message=c["message"]
    return dict(id=target,donor=donor if condition=="swap" else None,mode=condition,
                own_draft_sha256=digest(own),intervention_sha256=digest(replacement),
                own_empty=not bool(own.strip()),intervention_empty=not bool(replacement.strip()),
                request_sha256=hashlib.sha256(data).hexdigest(),
                message={k:message.get(k) for k in ("content","tool_calls")},
                finish_reason=c["finish_reason"],usage=result.get("usage"))


def run(args):
    if urlparse(args.url).hostname not in ("127.0.0.1","localhost","::1"):raise ValueError("expected local synthetic-only tunnel")
    pairs=[json.loads(line) for line in (HERE/"pairs.jsonl").read_text().splitlines()]
    originals=[json.loads(line) for line in args.native.read_text().splitlines()]
    records={r["id"]:r for r in originals if r["mode"]=="bounded" and r["scenario"]=="nps"}
    if set(records)!={p["id"] for p in pairs}:raise ValueError("prior bounded outcomes incomplete")
    if any(r["status"]!="ok" or len(r["stages"])!=2 for r in records.values()):raise ValueError("unsuccessful bounded NPS turn")
    base={k:r["stages"][1]["request"] for k,r in records.items()}
    tasks=[]
    for p in pairs:
        k,d=p["id"],p["donor"]
        tasks.extend([(k,d,"swap"),(k,k,"empty")])
        if p["replay"]:tasks.append((k,k,"self"))
    random.Random(391).shuffle(tasks)
    partial=args.output.with_suffix(".part")
    if args.output.exists():raise FileExistsError(args.output)
    done=set()
    if partial.exists():
        for l in partial.read_text().splitlines():
            r=json.loads(l)
            done.add((r["id"],r["mode"]))
    tasks=[t for t in tasks if (t[0],t[2]) not in done]
    with ThreadPoolExecutor(max_workers=4) as pool,partial.open("a") as out:
        for response in pool.map(lambda task:query(task,base,args.url),tasks):
            out.write(json.dumps(response,ensure_ascii=False)+"\n")
            out.flush()
    if len(partial.read_text().splitlines())!=108:raise ValueError("incomplete intervention")
    partial.replace(args.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--url",default="http://127.0.0.1:18084/v1")
    run(p.parse_args())
