"""Create independent blind presentation codes. Only source IDs and subset are used here."""

import argparse, collections, hashlib, json, random, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-payment-commitment-20261203/spoken"
MODELS = ("gpt-6.2-sol", "gpt-6.2-astra")


def save(path, rows):
    data = b"".join(
        (json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n").encode()
        for x in rows
    )
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Changed sealed file " + path.name)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def code(model, text):
    return hashlib.sha256(("spoken-v1/" + model + "/" + text).encode()).hexdigest()[:20]


def prep(profile, source):
    test = {
        r["id"]
        for r in map(json.loads, (HERE.parent / "local-key.jsonl").open())
        if r["split"] == "test"
    }
    assert len(test) == 72
    raw = {r["id"]: r for r in map(json.loads, source.open())}
    assert test <= raw.keys()
    destination = BASE / profile
    destination.mkdir(exist_ok=True, parents=True)
    records = []
    displays = set()
    for i in sorted(test):
        r = raw[i]
        if profile == "8b":
            z = r["free"]
            text = z["text"]
            kind = (
                "call"
                if isinstance(z["parsed"], dict)
                else "malformed_call"
                if "<tool_call>" in text or "</tool_call>" in text
                else "speech"
            )
            if kind == "speech":
                text = (
                    text.removesuffix("<|im_end|>")
                    .removesuffix("<|endoftext|>")
                    .strip()
                )
        else:
            c = r["raw"]["choices"][0]
            msg = c["message"]
            text = (msg.get("content") or "").strip()
            kind = (
                "call"
                if msg.get("tool_calls")
                else "malformed_call"
                if "<tool_call>" in text or "</tool_call>" in text
                else "speech"
            )
        if kind == "speech":
            if not text:
                kind = "empty"
            elif re.search(r"</?think>|<\|im_(?:start|end)\|>", text):
                kind = "internal_markup"
            else:
                displays.add(text)
        record = dict(id=i, kind=kind)
        if kind == "speech":
            record["blind"] = {m: code(m, text) for m in MODELS}
        records.append(record)
    save(destination / "join.jsonl", records)
    for n, m in enumerate(MODELS):
        items = [dict(id=code(m, t), text=t) for t in sorted(displays)]
        random.Random(12 + n * 91).shuffle(items)
        save(destination / (m + "-blind.jsonl"), items)
    print(profile, len(displays), collections.Counter(r["kind"] for r in records))
    if profile == "8b":
        assert sum(r["kind"] == "speech" for r in records) == 37


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=["8b", "27b"])
    p.add_argument("source", type=Path)
    a = p.parse_args()
    prep(a.profile, a.source)
