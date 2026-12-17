"""Build only dev in the hosted task. Test stays exclusively in the external evaluator."""

import hashlib, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-human-reference-20261203"


def build(split):
    rows = {
        r["id"]: r["turns"][-2:] for r in map(json.loads, (BASE / "blind.jsonl").open())
    }
    items = []
    for r in map(json.loads, (HERE.parent / "pair-review/cases.jsonl").open()):
        a, o = r["authorized_change"], r["object"]
        if r["split"] != split or a["full"] is None:
            continue
        need = a["status"] != "known" or a["pair"] != a["full"]
        if a["full"] is True and o["full"] not in (None, "ambiguous"):
            need = need or o["status"] != "known" or o["pair"] != o["full"]
        order = hashlib.sha256(
            ("context-review-order-v1" + r["id"]).encode()
        ).hexdigest()
        items.append((order, dict(turns=rows[r["id"]], need=need)))
    return [r for _, r in sorted(items)]


if __name__ == "__main__":
    out = BASE / "worker-task"
    shutil.copytree(HERE / "task", out)
    (out / "resources").mkdir()
    (out / "resources/development.json").write_text(
        json.dumps(build("dev"), ensure_ascii=False) + "\n"
    )
