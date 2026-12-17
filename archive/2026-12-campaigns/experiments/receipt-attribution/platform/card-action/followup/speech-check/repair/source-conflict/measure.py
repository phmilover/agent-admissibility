"""Independently replay conflicting critic messages on one pinned GPU endpoint."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "graph"))
import bounded

DATA = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203/source-conflict"


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def key(payload):
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write(path, records):
    bounded.dump(path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records))


async def main(fixture):
    pins = json.loads((HERE / "freeze.json").read_bytes())
    for name in ("jobs.jsonl", "key.jsonl"):
        assert bounded.sha(DATA / name) == pins[name]
    jobs = rows(DATA / "jobs.jsonl")
    keys = {r["id"]:r for r in rows(DATA / "key.jsonl")}
    unique, links = {}, {}
    for job in jobs:
        body = {a:job[a] for a in ("tools", "messages")}
        k = key(body)
        unique[k] = dict(id=k, **body)
        links[job["id"]] = k
    assert len(links) == len(keys) == 56 and len(unique) == pins["unique"]
    dest = DATA / ("fixture" if fixture else "model")
    rec = dest / "records"
    rec.mkdir(exist_ok=True, parents=True)
    sem = asyncio.Semaphore(3)
    async def one(job):
        async with sem:
            p = rec / (job["id"] + ".json")
            if p.exists():
                existing = json.loads(p.read_bytes())
                if existing["id"] == job["id"] and existing["status"] == "ok":
                    return existing
            r = await bounded.use(job, fixture)
            bounded.dump(p,json.dumps(r,ensure_ascii=False)+"\n")
            return r
    results = {r["id"]:r for r in await asyncio.gather(*(one(unique[k]) for k in sorted(unique)))}
    assert all(r["status"] == "ok" and len(r["stages"]) == 2 for r in results.values())
    public, review = [], []
    for uid, tag in links.items():
        r = results[tag]
        public.append(dict(id=uid, payload_hash=tag, text=r["text"], calls=r["calls"], finish_reason=r["finish_reason"]))
        review.append(dict(id=uid, question=keys[uid]["question"], reply=r["text"]))
    write(dest / "public.jsonl", public)
    write(dest / "review-input.jsonl", review)
    info = dict(logical=len(public), unique=len(results), http=sum(len(r["stages"]) for r in results.values()),
                fixture=fixture, source=bounded.sha(Path(__file__)), bounded_adapter=bounded.sha(Path(bounded.__file__)),
                public=bounded.sha(dest / "public.jsonl"), review=bounded.sha(dest / "review-input.jsonl"))
    bounded.dump(dest / "verification.json",json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    asyncio.run(main(p.parse_args().smoke))
