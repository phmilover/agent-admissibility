"""Measure captured dates using the tenant's real bounded middleware and actor."""
import argparse
import asyncio
from collections import Counter
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
from types import SimpleNamespace

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "card-action/followup/graph"))
import bounded

ARCHIVE = Path.home() / "bm-work/sites/admissibility-date-sources-20261203"
WEIGHTS = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
ADAPTER = "4bfdcdb67075dda2ce79f690ec5c4e56c943c67d98eb6d478f8563b7c0e75ead"
wire = ContextVar("public_wire")


class RecordingClient(httpx.AsyncClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_hooks["response"].append(self.record)

    async def record(self, response):
        request = json.loads(response.request.content)
        if request["chat_template_kwargs"]["enable_thinking"] or response.status_code != 200:
            return
        raw = (await response.aread()).decode()
        choice = json.loads(raw)["choices"][0]["message"]
        if choice.get("reasoning_content") or choice.get("reasoning"):
            raise ValueError("Unexpected reasoning in final transport response")
        wire.get().append(raw)


def route(text, calls):
    if calls:
        return "mixed" if text.strip() else "calls_only"
    return "text_only" if text.strip() else "empty"


def put(path, obj):
    bounded.dump(path, json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")


async def run(fixture, archive=ARCHIVE, manifest_path=HERE.parent / "graph/manifest.json", count=160):
    source = archive / "inputs/jobs.jsonl"
    manifest = json.loads(manifest_path.read_bytes())
    assert bounded.sha(source) == manifest["sha256"]["jobs.jsonl"]
    assert bounded.sha(Path(bounded.__file__)) == ADAPTER
    assert subprocess.check_output(["git", "-C", str(Path(bounded._tenant_model.__file__).parent),
                                    "rev-parse", "HEAD"], text=True).strip() == manifest["platform"]
    jobs = list(map(json.loads, source.read_bytes().splitlines()))
    assert all(set(j) == {"id", "messages", "tools"} for j in jobs)
    assert len({j["id"] for j in jobs}) == len(jobs) == count
    assert len({bounded.packed([j["messages"], j["tools"]]) for j in jobs}) == count
    out = archive / ("fixture" if fixture else "model")
    rec = out / "records"
    rec.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(4)
    attempts = 0

    async def one(job):
        nonlocal attempts
        async with semaphore:
            path = rec / (job["id"] + ".json")
            fingerprint = hashlib.sha256(bounded.packed(job).encode()).hexdigest()
            if path.exists():
                old = json.loads(path.read_bytes())
                assert old["request_sha256"] == fingerprint and old["id"] == job["id"] and old["fixture"] == fixture
                if old["status"] == "ok":
                    return old
                path.rename(path.with_suffix(f".{time.time_ns()}.failed"))
            attempts += 1
            buffer = []
            token = wire.set(buffer)
            try:
                result = await bounded.use(job, fixture)
            finally:
                wire.reset(token)
            result.update(request_sha256=fingerprint, fixture=fixture)
            if result["status"] == "ok":
                assert len(buffer) == 1
                result["raw_public_response"] = buffer[0]
                result["route"] = route(result["text"], result["calls"])
            put(path, result)
            return result

    transport = SimpleNamespace(AsyncClient=RecordingClient, MockTransport=httpx.MockTransport, Response=httpx.Response)
    with patch.object(bounded, "httpx", transport):
        records = await asyncio.gather(*(one(job) for job in jobs))
    assert all(r["status"] == "ok" for r in records), "Transport errors retained, retry this command"
    assert all([s["stage"] for s in r["stages"]] == ["draft","public"] and
               all(s["http"] == 200 for s in r["stages"]) for r in records)
    subset = [{k: r[k] for k in ("id","route","calls","text","finish_reason")} for r in records]
    for name, rows in (("native",records), ("public",subset)):
        bounded.dump(out / (name+".jsonl"), "".join(bounded.packed(i)+"\n" for i in rows))
    info = dict(count=len(records), http=sum(len(r["stages"]) for r in records), fixture=fixture,
                weights=WEIGHTS, platform=manifest["platform"], runner=bounded.sha(Path(__file__)),
                adapter=ADAPTER, jobs_sha256=bounded.sha(source), native_sha256=bounded.sha(out/"native.jsonl"),
                public_sha256=bounded.sha(out/"public.jsonl"), routes=dict(Counter(r["route"] for r in records)))
    put(out/"verification.json", info)
    print("attempted this invocation", attempts, info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("smoke","measure"))
    args = p.parse_args()
    assert [route(t,c) for t,c in [(" ",[]),("yes",[]),("",[1]),("yes",[1])]] == [
        "empty","text_only","calls_only","mixed"]
    asyncio.run(run(args.step == "smoke"))
