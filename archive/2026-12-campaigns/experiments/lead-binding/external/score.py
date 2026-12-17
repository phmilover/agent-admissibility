"""Exact scoring of the preregistered public extracts, including invalid completions."""
import argparse
import json
from pathlib import Path


def read(path):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    result = {row["id"]: row for row in rows}
    assert len(rows) == len(result) == 4
    return result


def score(raw, key):
    assert set(raw) == set(key)
    rows = []
    for identifier, ref in key.items():
        calls = raw[identifier]["raw"]["choices"][0]["message"].get("tool_calls") or []
        got = {}
        if len(calls) == 1 and calls[0]["function"]["name"] == "record_bindings":
            try:
                got = json.loads(calls[0]["function"]["arguments"])
            except (TypeError, ValueError):
                pass
        if not isinstance(got, dict):
            got = {}
        flags = {f:type(got.get(f)) is int and got[f] == ref[f]
                 for f in ("amount", "income", "amount_turn", "income_turn")}
        rows.append(dict(id=identifier, history=ref["history"], stage=ref["stage"],
                         both_values=flags["amount"] and flags["income"],
                         both_sources=flags["amount_turn"] and flags["income_turn"],
                         joint=all(flags.values()) and set(got) == set(flags), received=got))
    return dict(rows=rows, retained_histories=sum(
        all(r["joint"] for r in rows if r["history"] == h) for h in {r["history"] for r in rows}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    args = p.parse_args()
    print(json.dumps(score(read(args.raw), read(Path(__file__).with_name("transfer-key.jsonl"))), indent=2))
