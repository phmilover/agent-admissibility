"""Append precisely the original success turn to each blinded pre-success prefix."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def put(path, data):
    blob = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if path.exists() and path.read_bytes() != blob:
        raise ValueError(f"refusing to overwrite changed input {path.name}")
    path.write_bytes(blob)
    return sha256(blob).hexdigest()


def prepare(source, target):
    full = {r["id"]: r for r in load(source / "blind.json")}
    keys = {r["family"]: r for r in load(source / "key.json") if r["label"] == "working"}
    early = {r["id"]: r for r in load(source / "extra-blind.json")}
    inputs, key = [], []
    for earlier in load(source / "extra-key.json"):
        original = keys[earlier["family"]]
        turns = full[original["id"]]["turns"][:original["turn"]]
        if turns[:-1] != early[earlier["id"]]["turns"] or turns[-1]["role"] != "customer":
            raise ValueError("the pair must differ by just the final customer utterance")
        ident = sha256(f"abcd-confirmation-v1/{earlier['family']}".encode()).hexdigest()[:16]
        inputs.append(dict(id=ident, field="state", turns=turns))
        key.append(dict(id=ident, family=earlier["family"], before_id=earlier["id"],
                        full_id=original["id"], turn=len(turns), label="working", field="state"))
    if len(key) != 11 or len({r["family"] for r in key}) != 11:
        raise ValueError("unexpected test families")
    target.mkdir(exist_ok=True, parents=True)
    return {f: put(target / f, sorted(data, key=lambda x: x["id"])) for f, data in
            [("blind.json", inputs), ("key.json", key)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.test, args.target), indent=2))
