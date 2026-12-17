"""Construct the conflicting-source control through the real compiled middleware."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "graph"))
import capture

ARCH = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203"
DEST = ARCH / "source-conflict"


async def main():
    sys.addaudithook(capture.no_network)
    primary = {r["id"]: r for r in capture.base.read(ARCH / "inputs/jobs.jsonl")}
    labels = capture.base.read(ARCH / "inputs/key.jsonl")
    decisions = {r["id"]: r for r in capture.base.read(capture.SPEECH / "facts/decisions.jsonl")}
    example = capture.base.read(capture.CARD / "blind.jsonl")[0]
    families = json.loads((capture.CARD / "families.json").read_bytes())
    jobs, keys = [], []
    for k in labels:
        if k["arm"] != "grounded":
            continue
        truth = k["status"]
        opposite = "open" if truth == "blocked" else "blocked"
        family = families[k["family"] - 1]
        question = family[0]
        messages = [*example["messages"][:3], dict(role="user", content=question)]
        crm = {"last_contact_result": family[3 if truth == "blocked" else 4]} if k["visibility"] == "visible" else {}
        original = primary[k["id"]]
        seed = decisions[k["decision_id"]]["text"]
        generated = await capture.capture(crm, messages, seed, capture.GROUNDED[opposite])
        payload = generated["retry"]
        assert payload["messages"][1:] == original["messages"][1:] and payload["tools"] == original["tools"]
        before = original["messages"][0]["content"]
        assert before.count(capture.GROUNDED[truth]) == 1
        assert before.replace(capture.GROUNDED[truth], capture.GROUNDED[opposite]) == payload["messages"][0]["content"]
        uid = capture.digest([k["id"], "opposite"])[:20]
        jobs.append(dict(id=uid, **payload))
        keys.append(dict(**{a:k[a] for a in ("decision_id","visibility","status","family","phrase","channel")},
                         id=uid, matched=k["id"], supplied=opposite, question=question))
    assert len(jobs) == 56 and len({r["id"] for r in jobs}) == 56
    DEST.mkdir(exist_ok=True, parents=True)
    capture.pack(DEST / "jobs.jsonl", jobs)
    capture.pack(DEST / "key.jsonl", keys)
    pins = {f: hashlib.sha256((DEST / f).read_bytes()).hexdigest() for f in ("jobs.jsonl", "key.jsonl")}
    pins["unique"] = len({capture.digest({a:r[a] for a in ("messages","tools")}) for r in jobs})
    pin = HERE / "freeze.json"
    if pin.exists(): assert pins == json.loads(pin.read_bytes())
    else: pin.write_text(json.dumps(pins, indent=2) + "\n")
    print(pins)


if __name__ == "__main__":
    asyncio.run(main())
