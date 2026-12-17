"""Offline transcript routing, schema, transport, scoring and restart fixture."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from run import load, parse, run
from score import BASE, baseline, read, score

rows = load()


def fake(url, request):
    assert set(request["messages"][1]) == {"role", "content"}
    turns = json.loads(request["messages"][1]["content"])
    assert all(set(t) == {"role", "text", "turn"} for t in turns)
    value = {"permission": "granted", "operation": "payment", "source_turn": len(turns)}
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "record_permission",
                                "arguments": json.dumps(value),
                            }
                        }
                    ]
                },
            }
        ]
    }


with TemporaryDirectory() as tmp:
    result = run(rows, Path(tmp), "unused", "fixture", fake)
    assert len(result) == 216 and all(r["status"] == "ok" for r in result)

    assert all(
        r["prediction"]["source_turn"]
        == len(next(x for x in rows if x["id"] == r["id"])["turns"])
        for r in result
    )
    assert sum(r["mode"] == "full" for r in result[::2]) == 54

    def forbid(*args):
        raise AssertionError("Cache replay contacted server")

    assert run(rows, Path(tmp), "unused", "fixture", forbid) == result
    assert parse({"choices": []}, rows[0]) is None
gold = read(BASE / "consensus-key.jsonl")
lookup = {r["id"]: r for r in rows}
key = {r["id"]: r for r in gold}
pairs = {
    n: read(BASE / (n + ".jsonl")) for n in ("different_consents", "different_actions")
}
fixture = {
    i: {
        "permission": "granted" if k["authorized_change"] else "not_granted",
        "operation": k["object"] if k["authorized_change"] else None,
        "source_turn": len(lookup[i]["turns"]) if k["authorized_change"] else None,
    }
    for i, k in key.items()
}
metrics = score(fixture, lookup, key, pairs)
for s in metrics.values():
    assert (
        s["binary_correct"][0] == s["binary_correct"][1]
        and s["different_actions"]["both"][0] == s["different_actions"]["both"][1]
    )
print(
    "216 full/truncated blind requests, native-to-original source mapping, 216 checkpoint replays, malformed-call handling and perfect scorer fixture passed."
)
