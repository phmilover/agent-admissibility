"""Split by new product identity; each five-member reference panel stays together."""

import hashlib, json
from pathlib import Path

p = Path(__file__).resolve().parent
key = [
    json.loads(l)
    for path in ("author-key.jsonl", "response-author-key.jsonl")
    for l in (p / path).open()
]


def h(s):
    return hashlib.sha256(
        ("consent-reference-product-split-v1/" + s).encode()
    ).hexdigest()


products = sorted({r["product"] for r in key}, key=h)
assert len(products) == 4
split = {name: "dev" if n < 2 else "test" for n, name in enumerate(products)}
data = [
    {
        "id": k["id"],
        "family": k["family"],
        "product": k["product"],
        "split": split[k["product"]],
    }
    for k in sorted(key, key=lambda r: r["id"])
]
assert len({r["id"] for r in data}) == 80
for part in ("dev", "test"):
    rows = [r for r in data if r["split"] == part]
    assert len(rows) == 40 and len({r["family"] for r in rows}) == 8
(p / "split.json").write_text(
    json.dumps(
        {"product_assignment": split, "assignment": data}, ensure_ascii=False, indent=2
    )
    + "\n"
)
