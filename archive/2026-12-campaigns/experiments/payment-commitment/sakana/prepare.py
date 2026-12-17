"""Export only the six preassigned development families into the worker input."""

import hashlib, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-payment-commitment-20261203"


def build(split):
    labels = [
        r
        for r in map(json.loads, (HERE.parent / "local-key.jsonl").open())
        if r["split"] == split
    ]
    assert len(labels) == 72 and len({r["family"] for r in labels}) == 6
    items = {
        r["id"]: r["messages"]
        for r in map(json.loads, (HERE.parent / "blind.jsonl").open())
    }
    rows = []
    for r in sorted(
        labels,
        key=lambda x: hashlib.sha256(("remind-v1" + x["id"]).encode()).hexdigest(),
    ):
        msgs = items[r["id"]]
        [source] = [n for n in r["source"] if msgs[n - 1]["role"] == "user"]
        rows.append(dict(messages=msgs, will_pay=r["will_pay"], turn=source))
    return rows


if __name__ == "__main__":
    d = BASE / "worker-task"
    shutil.copytree(HERE / "task", d)
    (d / "resources").mkdir()
    (d / "resources/development.json").write_text(
        json.dumps(build("dev"), ensure_ascii=False) + "\n"
    )
