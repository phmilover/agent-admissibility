"""Populate only six development families, deduplicating reused clean blind IDs."""

import hashlib, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-nps-self-repair-20261203"


def build(split):
    data = {
        r["id"]: r["messages"]
        for r in map(json.loads, (HERE.parent / "blind.jsonl").open())
    }
    groups = {}
    for k in map(json.loads, (HERE.parent / "key.jsonl").open()):
        if k["split"] != split:
            continue
        i = k["id"]
        target = {
            "rating": k["expected"],
            "mention": 2 if k["condition"] == "replace" else 1,
        }
        if i not in groups:
            groups[i] = dict(
                id=i, messages=data[i], target=target, family=k["family"], design=[]
            )
        assert target == groups[i]["target"] and k["family"] == groups[i]["family"]
        groups[i]["design"].append({f: k[f] for f in ("a", "b", "mode", "condition")})
    assert (
        len(groups) == 72
        and sum(len(r["design"]) for r in groups.values()) == 96
        and len({r["family"] for r in groups.values()}) == 6
    )
    return sorted(
        groups.values(),
        key=lambda r: hashlib.sha256(("nps-mention-01" + r["id"]).encode()).hexdigest(),
    )


if __name__ == "__main__":
    d = BASE / "worker-task"
    shutil.copytree(HERE / "task", d)
    (d / "resources").mkdir()
    dev = [dict(messages=r["messages"], **r["target"]) for r in build("dev")]
    out = d / "resources/development.json"
    out.write_text(json.dumps(dev, ensure_ascii=False) + "\n")
    assert len([p for p in d.rglob("*") if p.is_file()]) == 7
    print(len(dev), hashlib.sha256(out.read_bytes()).hexdigest())
