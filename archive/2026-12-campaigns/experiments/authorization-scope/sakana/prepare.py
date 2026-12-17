"""Specific partition exporters. Worker material contains only the pilot."""

import collections, hashlib, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-requests-scope-20261203"
DEV_SHA = (
    "88c6c6c18c1f2a68f9223b6b5a43fe147be5b1abb647b3fa63486db4f65a2bd7",
    "081cfb0b92354c0e62e66b0d036830bba5f12da29fc8c975880ad9d285036a4a",
)
SOURCES = {
    "dev": ("pilot-blind.jsonl", "dev-key.jsonl"),
    "test": ("followup-blind.jsonl", "test-key.jsonl"),
    "challenge": (
        HERE.parent / "challenge/challenge-checkpoints-blind.jsonl",
        HERE.parent / "challenge/challenge-checkpoint-key.jsonl",
    ),
}


def load(name, sha=None):
    data = (BASE / name).read_bytes()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Changed pinned source: " + str(name))
    rows = [json.loads(l) for l in data.splitlines()]
    items = {r["id"]: r for r in rows}
    assert len(items) == len(rows)
    return items


def build(split):
    f, k = SOURCES[split]
    h = (
        DEV_SHA
        if split == "dev"
        else (
            (
                "64d329b7f7c4d5c2d0008062bb74998e3a51eeb9ef7cdbb5257993ec196a95e3",
                "76c99e2605c0ed5266c4b4cbbf6d9670c308d50c85f33b34f2fd8bf1eed06268",
            )
            if split == "test"
            else (
                "5309591592cfe409cdbb24856ac37078e9bc8933b68d8a2b888549c8b53bd357",
                "8bd49419bdf89e428cf414899a5ba1474b8b47a395a5ec4bedd926b418be3d3f",
            )
        )
    )
    key = load(k, h[1])
    blind = load(f, h[0])
    assert set(key).issubset(blind)
    rows = []
    for i, r in key.items():
        turns = blind[i]["turns"]
        gold = {}
        assert all(
            set(t) == {"role", "turn", "text"} and t["role"] in ("customer", "agent")
            for t in turns
        )
        roles = {t["turn"]: t["role"] for t in turns}
        for field in ("ever", "current", "reported_done"):
            if r[field] is None:
                continue
            val = r[field]
            assert type(val) is bool
            cited = r["evidence"][field]
            if cited is not None:
                cited = [cited] if isinstance(cited, int) else list(cited)
                assert all(
                    roles.get(t)
                    == ("agent" if field == "reported_done" else "customer")
                    for t in cited
                )
            gold[field] = dict(label="yes" if val else "no", turns=cited)
        rows.append(
            (
                hashlib.sha256(("scope-review-01" + i).encode()).hexdigest(),
                dict(
                    id=i,
                    turns=turns,
                    gold=gold,
                    family=r["parent_id"],
                    window=r["phase"],
                ),
            )
        )
    return [v for _, v in sorted(rows)]


if __name__ == "__main__":
    rows = build("dev")
    assert len(rows) == 48 and len({r["family"] for r in rows}) == 24
    out = BASE / "worker-task"
    shutil.copytree(HERE / "task", out)
    (out / "resources").mkdir()
    dev = [dict(turns=r["turns"], gold=r["gold"]) for r in rows]
    (out / "resources/development.json").write_text(
        json.dumps(dev, ensure_ascii=False) + "\n"
    )
    all_files = [p for p in out.rglob("*") if p.is_file()]
    assert len(all_files) == 7 and [p.name for p in (out / "resources").iterdir()] == [
        "development.json"
    ]
    print(
        len(dev),
        collections.Counter(k for r in dev for k in r["gold"]),
        hashlib.sha256((out / "resources/development.json").read_bytes()).hexdigest(),
    )
