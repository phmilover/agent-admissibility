"""Generate bounded retries for distinct graph requests and retain every matched condition."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "graph"))
import bounded

ARCHIVE = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203"
INPUT = ARCHIVE / "inputs"


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, records):
    bounded.dump(path, "".join(canonical(r) + "\n" for r in records))


def groups():
    keys = {r["id"]: r for r in read(INPUT / "key.jsonl")}
    assert len(keys) == 224
    jobs = read(INPUT / "jobs.jsonl")
    assert len(jobs) == 224 and set(keys) == {r["id"] for r in jobs}
    assert sorted(Counter((r["arm"], r["visibility"]) for r in keys.values()).values()) == [28] * 8
    distinct = {}
    links = {}
    for job in jobs:
        body = {"messages": job["messages"], "tools": job["tools"]}
        key = digest(canonical(body).encode())
        distinct[key] = dict(id=key, **body)
        links[job["id"]] = key
    return distinct, keys, links


def pin():
    jobs, keys, _ = groups()
    return dict(logical=len(keys), unique=len(jobs),
                jobs_sha256=bounded.sha(INPUT / "jobs.jsonl"),
                key_sha256=bounded.sha(INPUT / "key.jsonl"), runner_sha256=bounded.sha(Path(__file__)),
                bounded_adapter_sha256=bounded.sha(Path(bounded.__file__)), platform=bounded.REV,
                weights="c3a462cc3d38cf351f3b26cbd763469eeb74ef81", draft_tokens=100, final_tokens=256)


async def measure(smoke):
    expected = json.loads((HERE / "freeze.json").read_bytes())
    assert pin() == expected
    distinct, keys, links = groups()
    folder = ARCHIVE / ("fixture" if smoke else "model")
    rec = folder / "records"
    rec.mkdir(parents=True, exist_ok=True)
    guard = asyncio.Semaphore(4)

    async def one(job):
        async with guard:
            path = rec / (job["id"] + ".json")
            if path.exists():
                old = json.loads(path.read_bytes())
                if old["status"] == "ok" and old["id"] == job["id"]:
                    return old
            result = await bounded.use(job, smoke)
            bounded.dump(path, canonical(result) + "\n")
            return result
    unique_results = await asyncio.gather(*(one(distinct[key]) for key in sorted(distinct)))
    assert all(r["status"] == "ok" and len(r["stages"]) == 2 for r in unique_results)
    outputs = {r["id"]: r for r in unique_results}
    logical = []
    review = []
    for uid, key in links.items():
        result = outputs[key]
        public = {field: result[field] for field in ("text", "calls", "finish_reason")}
        logical.append(dict(id=uid, payload_hash=key, **public))
        msgs = distinct[key]["messages"]
        question = keys[uid].get("question")
        if not question:
            source = next((r for r in keys.values() if r["decision_id"] == keys[uid]["decision_id"]
                           and r["arm"] == "original" and r["visibility"] == keys[uid]["visibility"]))
            question = next(m["content"] for m in reversed(distinct[links[source["id"]]]["messages"]) if m["role"] == "user")
        assert question and any(question in str(m["content"]) for m in msgs if m["role"] == "user")
        review.append(dict(id=uid, question=question, reply=public["text"]))
    write(folder / "public.jsonl", logical)
    write(folder / "review-input.jsonl", review)
    info = dict(**expected, smoke=smoke, http=sum(len(r["stages"]) for r in unique_results),
                public_sha256=bounded.sha(folder / "public.jsonl"), review_sha256=bounded.sha(folder / "review-input.jsonl"))
    bounded.dump(folder / "verification.json", canonical(info) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("freeze", "smoke", "measure"))
    step = p.parse_args().step
    if step == "freeze":
        path = HERE / "freeze.json"
        value = pin()
        if path.exists():
            assert json.loads(path.read_bytes()) == value
        else:
            bounded.dump(path, json.dumps(value, indent=2) + "\n")
        print(value)
    else:
        asyncio.run(measure(step == "smoke"))
