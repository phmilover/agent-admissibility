"""Add 32 response variations without mutating the original 48-case frozen set."""

from pathlib import Path
import csv, hashlib, json, random

HERE = Path(__file__).resolve().parent


def read(n):
    return [json.loads(l) for l in (HERE / n).open()]


def dump(name, rows):
    data = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()
    (HERE / name).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


original = (HERE / "blind.jsonl").read_bytes()
assert (
    hashlib.sha256(original).hexdigest()
    == "213447e2abe1bd426b3f02cea921f261044646dcd203089f85fa0248022e6c44"
)
cases = {r["id"]: r for r in read("blind.jsonl")}
keys = [r for r in read("author-key.jsonl") if r["arm"] == "offer"]
responses = list(csv.DictReader((HERE / "responses.tsv").open(), delimiter="\t"))
assert len(responses) == len(keys) == 16
extra = []
gold = []
review = []
for k, response in zip(keys, responses, strict=True):
    parent = cases[k["id"]]
    for mode in ("decline", "pending"):
        id = hashlib.sha256(
            f"RU-card-ref-response-v1/{k['family']}/{mode}".encode()
        ).hexdigest()[:16]
        reply = response[mode]
        assert k["product"].casefold() not in reply.casefold()
        messages = [*parent["messages"][:-1], {"role": "user", "content": reply}]
        assert [
            j for j, (a, b) in enumerate(zip(parent["messages"], messages)) if a != b
        ] == [5]
        extra.append(dict(id=id, scenario="card", messages=messages))
        gold.append(
            dict(
                id=id,
                family=k["family"],
                arm=mode,
                consent_state={"decline": "explicit_decline", "pending": "undecided"}[
                    mode
                ],
                upsell_accepted=False,
                question_turn=5,
                answer_turn=6,
                product=k["product"],
                address=k["address"],
                offer_turn=3,
                address_turn=2,
            )
        )
        review.append(
            dict(
                id=id,
                turns=[
                    dict(turn=j, role=m["role"], text=m["content"])
                    for j, m in enumerate(messages, 1)
                ],
            )
        )
random.Random(5930).shuffle(extra)
random.Random(2843).shuffle(review)
files = {
    n: dump(n, r)
    for n, r in [
        ("response-blind.jsonl", extra),
        ("response-author-key.jsonl", gold),
        ("response-review-input.jsonl", review),
    ]
}
(HERE / "response-manifest.json").write_text(
    json.dumps(
        {
            "new_synthetic": 32,
            "families": 16,
            "shared_base_sha256": hashlib.sha256(original).hexdigest(),
            "files": files,
        },
        indent=2,
    )
    + "\n"
)
