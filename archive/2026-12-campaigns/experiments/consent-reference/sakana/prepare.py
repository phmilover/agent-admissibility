"""Write public worker-visible dev only; store anonymous lookup and closed test externally."""

import hashlib, json, sys
from pathlib import Path

src = Path(__file__).resolve().parents[1]
dst = Path(sys.argv[1])
dst.mkdir(exist_ok=True, parents=True)


def load(n):
    return {r["id"]: r for r in map(json.loads, (src / n).open())}


cases = load("blind.jsonl") | load("response-blind.jsonl")
gold = load("author-key.jsonl") | load("response-author-key.jsonl")
assignment = {
    r["id"]: r for r in json.loads((src / "split.json").read_text())["assignment"]
}
assert set(cases) == set(gold) == set(assignment)
docs = {"dev": [], "test": []}
detail = {}
for i, c in sorted(cases.items()):
    g = gold[i]
    a = assignment[i]
    arm = g["arm"]
    subj = {"address": "address", "info": "information"}.get(arm, "product")
    val = {"offer": "accepted", "decline": "declined"}.get(arm, "undecided")
    docs[a["split"]].append(
        {"messages": c["messages"], "object": subj, "decision": val}
    )
    detail[i] = {
        "family": a["family"],
        "arm": arm,
        "split": a["split"],
        "object": subj,
        "decision": val,
    }
manifest = {}
for split, rows in docs.items():
    p = dst / (split + ".json")
    p.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest[split] = hashlib.sha256(p.read_bytes()).hexdigest()
p = dst / "lookup.json"
p.write_text(json.dumps(detail, ensure_ascii=False) + "\n")
(src / "sakana/packet.json").write_text(
    json.dumps(
        {
            "sha256": manifest,
            "workers_see": "Only 40 anonymized examples from dev.json; neither test nor lookup is mounted.",
        },
        indent=2,
    )
    + "\n"
)
