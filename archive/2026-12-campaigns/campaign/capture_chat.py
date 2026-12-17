"""Capture independent requests from a frozen local experiment through the RunPod tunnel."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import random
import sys
import time
from urllib.error import URLError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/support-external/saas/model"))
from native import atomic, digest, packed, post

ENDPOINT="http://127.0.0.1:18084/v1/chat/completions"


def capture(jobs,out,manifest,seed,send=post):
    jobs=list(jobs)
    identities={(case,mode) for case,mode,_ in jobs}
    if not jobs or len(identities)!=len(jobs):
        raise ValueError("Empty queue or duplicate case and mode")
    random.Random(seed).shuffle(jobs)
    records=out/"records"
    records.mkdir(parents=True,exist_ok=True)
    def one(job):
        case,mode,request=job
        fingerprint=digest(packed(request))
        path=records/(digest(packed([case,mode]))+".json")
        if path.exists():
            row=json.loads(path.read_bytes())
            assert (case,mode,fingerprint)==(row["id"],row["mode"],row["request_sha256"])
            return row
        for attempt in range(3):
            try:
                raw=send(ENDPOINT,request);break
            except (URLError,OSError) as exc:
                code=getattr(exc,"code",0)
                if attempt==2 or 400<=code<500 and code!=429:raise
                time.sleep(2**attempt)
        if len(raw.get("choices",[]))!=1:
            raise ValueError("Unexpected server response")
        row=dict(id=case,mode=mode,request_sha256=fingerprint,raw=raw)
        atomic(path,packed(row))
        return row
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_manifest=dict(**manifest,seed=seed,n=len(jobs),capture=digest(Path(__file__).read_bytes()),
                          transport=digest(Path(sys.modules["native"].__file__).read_bytes()))
        mp=out/"manifest.json"
        if mp.exists() and json.loads(mp.read_bytes())!=run_manifest:
            raise ValueError("Archive belongs to a different experiment version")
        atomic(mp,packed(run_manifest))
        with ThreadPoolExecutor(4) as pool:
            result=list(pool.map(one,jobs))
        atomic(out/"native.jsonl",b"".join(packed(r)+b"\n" for r in result))
        return result
