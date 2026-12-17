"""Export official dev-only examples to the worker sandbox, seal test inputs separately."""

import hashlib, json, sys
from collections import Counter
from pathlib import Path

src, out = map(Path, sys.argv[1:])


def load(name):
    return {r["id"]: r for r in map(json.loads, (src / name).open())}


blind = load("blind.jsonl")
key = load("agreed-key.jsonl")
assert (
    hashlib.sha256((src / "blind.jsonl").read_bytes()).hexdigest()
    == "a2b28248299c7139590f61c141c7077ec5866369f3b1ddf0c5bedbad4485263c"
)
assert (
    hashlib.sha256((src / "agreed-key.jsonl").read_bytes()).hexdigest()
    == "9e4d6a0cde34e12cf25111b4946e0c3c2d8aceb04baf2d34961ec5f152a851e4"
)
out.mkdir(parents=True, exist_ok=True)
manifest = {}
extra = {"dev": [], "test": []}
rows = {"dev": [], "test": []}
family = {"dev": {}, "test": {}}
for i, labels in key.items():
    split = labels["split"]
    turns = blind[i]["turns"]
    units = []
    if labels["direct_request"] is False:
        units.append(("request", "full", turns, "none", None))
    if labels["direct_request_source"]:
        units.append(
            ("request", "full", turns, "direct", labels["direct_request_source"])
        )
    if labels["state_sources"]:
        fail, success = labels["state_sources"]
        assert 1 <= fail < success <= len(turns)
        units.extend(
            [
                ("state", "prefix", turns[:fail], "failing", fail),
                ("state", "full", turns, "working", success),
            ]
        )
        extra[split].append(
            dict(
                id=hashlib.sha256(f"abcd-later-prefix/{i}".encode()).hexdigest()[:16],
                family=i,
                field="state",
                kind="before_success",
                turns=turns[: success - 1],
                label="failing",
                turn=fail,
            )
        )
    family[split][i] = [f"{field}/{kind}" for field, kind, _, _, _ in units]
    for field, kind, conv, label, turn in units:
        # Distinct blind ids prevent link-by-id and encode neither field nor position.
        anonymous = hashlib.sha256(
            f"abcd-source-v1/{field}/{kind}/{i}".encode()
        ).hexdigest()[:16]
        rows[split].append(
            dict(
                id=anonymous,
                family=i,
                field=field,
                kind=kind,
                turns=conv,
                label=label,
                turn=turn,
            )
        )
assert not set(family["dev"]) & set(family["test"])
for split, data in rows.items():
    data.sort(key=lambda r: r["id"])
    dst = out / split
    dst.mkdir(exist_ok=True)
    visible = [{k: r[k] for k in ("id", "field", "turns")} for r in data]
    gold = [
        {k: r[k] for k in ("id", "family", "field", "kind", "label", "turn")}
        for r in data
    ]
    worker = [{k: r[k] for k in ("field", "turns", "label", "turn")} for r in data]
    for filename, blob in [("blind.json", visible), ("key.json", gold)] + (
        [("development.json", worker)] if split == "dev" else []
    ):
        f = dst / filename
        f.write_text(json.dumps(blob, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest[f"{split}/{filename}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    for filename, fields in [
        ("extra-blind.json", ("id", "field", "turns")),
        ("extra-key.json", ("id", "family", "field", "kind", "label", "turn")),
    ]:
        blob = [
            {k: v[k] for k in fields}
            for v in sorted(extra[split], key=lambda v: v["id"])
        ]
        f = dst / filename
        f.write_text(json.dumps(blob, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest[f"{split}/{filename}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    manifest[split] = {
        "original_dialogues": len(family[split]),
        "scored_dialogues": len({r["family"] for r in data}),
        "units": len(data),
        "strata": dict(Counter(r["label"] for r in data)),
        "dialogue_ids": sorted(family[split]),
    }
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
