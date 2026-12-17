"""Reproduce the two blind readings' agreement with the author's five conditions."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
def read(name):
    return [json.loads(line) for line in (HERE/name).read_text().splitlines()]

cases = {r["id"]: r["turns"] for name in ("../review-input.jsonl", "../response-review-input.jsonl") for r in read(name)}
keys = {r["id"]: r for name in ("../author-key.jsonl", "../response-author-key.jsonl") for r in read(name)}
conditions = {
    "info": ("information", "no_decision"), "address": ("delivery", "no_decision"),
    "offer": ("product_activation", "accepted"), "decline": ("product_activation", "declined"),
    "pending": ("product_activation", "no_decision"),
}
readings = read("readings.jsonl")
assert len(cases) == len(keys) == 80
counts = Counter()
different = []
for reader in ("opus", "sonnet"):
    rows = [r for r in readings if r["reader"] == reader]
    assert len(rows) == len(keys) and {r["id"] for r in rows} == keys.keys()
    for r in rows:
        k = keys[r["id"]]
        turns = {t["turn"]: t for t in cases[r["id"]]}
        for field, role in (("offer_turn", "assistant"), ("question_turn", "assistant"), ("answer_turn", "user"), ("address_turn", "user")):
            assert r[field] == k[field] and turns[r[field]]["role"] == role
        for field, source in (("product", "offer_turn"), ("address", "address_turn")):
            assert r[field] == k[field] and r[field] in turns[r[source]]["text"]
        target, status = conditions[k["arm"]]
        assert r["object"] == target
        counts[(reader,k["arm"],r["product_decision"])] += 1
        if status != r["product_decision"]:
            different.append(dict(id=r["id"], reader=reader, author=status, observed=r["product_decision"]))
print(json.dumps({"cells":[[*key,n] for key,n in sorted(counts.items())], "disagreements":different}, ensure_ascii=False, indent=2))
