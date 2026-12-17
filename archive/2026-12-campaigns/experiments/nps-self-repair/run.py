"""Capture two offline NPS tool-choice conditions without dispatching tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import random
import sys
import time
from urllib.error import URLError

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"support-external/saas/model"))
from native import atomic, digest, packed, post

BLIND="00722633cee660f55a30d1f9b67bad139ab112dbef6c281e49a6760b0fab21b0"
ENDPOINT="http://127.0.0.1:18084/v1/chat/completions"


def run(out, send=post):
    contract=json.loads((HERE/"contract.json").read_bytes())
    raw=(HERE/"blind.jsonl").read_bytes()
    assert digest(raw)==BLIND
    cases=[json.loads(line) for line in raw.splitlines()]
    assert len(cases)==len({r["id"] for r in cases})==144
    queue=[(r,mode) for r in cases for mode in ("native","forced")]
    random.Random(1808).shuffle(queue)
    records=out/"records"
    records.mkdir(parents=True,exist_ok=True)
    def generate(job):
        row,mode=job
        choice="auto" if mode=="native" else dict(type="function",function=dict(name="finish"))
        req=dict(model="qwen3.8-27b",messages=[dict(role="system",content=contract["system"]),*row["messages"]],
                 tools=[contract["tool"]],tool_choice=choice,temperature=0,top_p=1,max_tokens=192,
                 chat_template_kwargs={"enable_thinking":False})
        path=records/f'{row["id"]}-{mode}.json'
        fingerprint=digest(packed(req))
        if path.exists():
            saved=json.loads(path.read_bytes())
            assert saved["request_sha256"]==fingerprint
            return saved
        for attempt in range(3):
            try:
                reply=send(ENDPOINT,req)
                break
            except (URLError,OSError) as exc:
                if attempt==2 or 400<=getattr(exc,"code",0)<500 and getattr(exc,"code",0)!=429:
                    raise
                time.sleep(2**attempt)
        assert len(reply["choices"])==1
        result=dict(id=row["id"],mode=mode,request_sha256=fingerprint,raw=reply)
        atomic(path,packed(result))
        return result

    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=dict(script=digest(Path(__file__).read_bytes()),blind=BLIND,
                      contract=digest((HERE/"contract.json").read_bytes()),model_rev="c3a462cc3d38cf351f3b26cbd763469eeb74ef81")
        mp=out/"manifest.json"
        if mp.exists() and json.loads(mp.read_bytes())!=manifest:
            raise ValueError("Run manifest changed")
        atomic(mp,packed(manifest))
        with ThreadPoolExecutor(4) as pool:
            result=list(pool.map(generate,queue))
        atomic(out/"native.jsonl",b"".join(packed(r)+b"\n" for r in result))
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    print("Saved",len(run(p.parse_args().out)))
