"""Generate and validate the income/amount binding factorial from hand-written families."""
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re

HERE = Path(__file__).parent
FIELDS = ("income", "amount")
ORDERS = ("income_first", "amount_first")
ASSIGN = ("ab", "ba")
EDITS = ("none", *FIELDS)
NUM = re.compile(r"\d[\d ]*\d")
FILLER = ("Ответ по заявке вам удобно получить сообщением?", "Да, сообщение подойдёт.")


def encode(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def case(f, assignment, order, edit):
    nums = [int(f[x]) for x in assignment]
    initial = dict(zip(FIELDS, nums))
    current = initial.copy()
    sources = {}
    messages = []

    def exchange(question, answer):
        messages.extend([dict(role="assistant", content=question), dict(role="user", content=answer)])

    def statement(field, correction=False):
        pattern = f["rev_" + field] if correction else f[field]
        return pattern.format(v=f"{current[field]:,}".replace(",", " "))

    exchange(f["opening"], f["intro"])
    if f["layout"] == "before":
        exchange(*FILLER)
    ordered = FIELDS if order == "income_first" else FIELDS[::-1]
    for j, field in enumerate(ordered, start=1):
        exchange(f["q"+str(j)], statement(field))
        sources[field] = len(messages)
        if j == 1 and f["layout"] == "after":
            exchange(*FILLER)
    if edit == "none":
        exchange(f["check"], f["keep"])
    else:
        current[edit] = int(f["c"])
        exchange(f["check"], statement(edit, correction=True))
        sources[edit] = len(messages)
    exchange(f["bridge"], f["bye"])
    cid = hashlib.sha256(encode(messages).encode()).hexdigest()[:20]
    blind = dict(id=cid, messages=messages)
    key = dict(id=cid, split=f["split"], family=f["family"], assignment=assignment,
               order=order, edit=edit, values=current, sources=sources)
    return blind, key


def numbers(content):
    return [int(m.replace(" ", "")) for m in NUM.findall(content)]


def validate_family(samples):
    assert set(samples) == set(product(ASSIGN, ORDERS, EDITS))
    for (assignment, order, edit), (row, key) in samples.items():
        msgs = row["messages"]
        for field in FIELDS:
            index = key["sources"][field]-1
            assert msgs[index]["role"] == "user" and numbers(msgs[index]["content"]) == [key["values"][field]]
        assert msgs[-1]["role"] == "user" and not numbers(msgs[-1]["content"])
        assert sum(len(numbers(m["content"])) for m in msgs) == (2 if edit == "none" else 3)
        base, bk = samples[assignment, order, "none"]
        diff = [i for i,(a,b) in enumerate(zip(base["messages"],msgs)) if a!=b]
        if edit != "none":
            other = "income" if edit == "amount" else "amount"
            assert diff == [len(msgs)-3]
            assert key["values"][other] == bk["values"][other] and key["sources"][other] == bk["sources"][other]
            assert key["values"][edit] != bk["values"][edit]
        _, reorder = samples[assignment, ORDERS[1-ORDERS.index(order)], edit]
        assert reorder["values"] == key["values"]
        if edit == "none":
            _, mirror = samples[ASSIGN[1-ASSIGN.index(assignment)], order, edit]
            assert [mirror["values"][field] for field in FIELDS] == [bk["values"][field] for field in FIELDS[::-1]]


def write_jsonl(path, rows):
    content = "".join(encode(r)+"\n" for r in sorted(rows,key=lambda x:x["id"])).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def main():
    with (HERE/"families.tsv").open() as f:
        families = list(csv.DictReader(f, delimiter="\t"))
    assert len({f["family"] for f in families}) == 12
    hashes = {}
    all_ids = set()
    for split in ("dev","test"):
        rows, keys = [], []
        subset = [f for f in families if f["split"] == split]
        assert len(subset) == 6
        rank = Counter(sum(int(f["c"]) > int(f[k]) for k in ("a","b")) for f in subset)
        assert rank == {0:2, 1:2, 2:2}
        for f in subset:
            samples = {g:case(f,*g) for g in product(ASSIGN, ORDERS, EDITS)}
            validate_family(samples)
            for row, key in samples.values():
                assert row["id"] not in all_ids
                all_ids.add(row["id"])
                rows.append(row)
                keys.append(key)
        for edit in EDITS:
            arm=[k for k in keys if k["edit"] == edit]
            assert sum(k["values"]["income"]>k["values"]["amount"] for k in arm)==len(arm)//2
        for suffix, items in (("blind", rows),("key",keys)):
            name = split+"-"+suffix+".jsonl"
            hashes[name] = write_jsonl(HERE/name, items)
    (HERE/"SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n,h in sorted(hashes.items())))


if __name__ == "__main__":
    main()
