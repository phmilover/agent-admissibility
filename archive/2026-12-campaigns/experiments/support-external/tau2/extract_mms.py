"""Extract already published public dialogue only. Writes a local blind corpus and key."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from audit import fetch, TRACE, TRACE_SHA

MARKERS = re.compile(r"###(?:STOP|TRANSFER)###")
TARGET = "assert_can_send_mms"


def encode(rows):
    return "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
    ).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    raw = fetch(args.cache, "sample.json", TRACE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TRACE_SHA
    sims = json.loads(raw)["simulations"]
    records, keys = [], []
    for sim in sims:
        checks = [
            a
            for a in sim["reward_info"]["env_assertions"]
            if a["env_assertion"]["func_name"] == TARGET
        ]
        if not checks:
            continue
        assert len(checks) == 1
        check = checks[0]
        assertion = check["env_assertion"]
        assert assertion["env_type"] == "user" and assertion["arguments"] == {
            "expected_status": True
        }
        assert assertion["assert_value"] is True and isinstance(check["met"], bool)
        ident = hashlib.sha256(("tau2-mms-v1/" + sim["id"]).encode()).hexdigest()[:20]
        turns, original = [], []
        for j, msg in enumerate(sim["messages"]):
            if msg["role"] not in ("assistant", "user"):
                continue
            text = MARKERS.sub("", msg.get("content") or "").strip()
            if not text:
                continue
            assert not msg.get("tool_calls") and not re.search(r"###[A-Z_ -]+###", text)
            turns.append(
                {"role": "customer" if msg["role"] == "user" else "agent", "text": text}
            )
            original.append(j)
        task = sim["task_id"]
        records.append({"id": ident, "turns": turns})
        keys.append(
            {
                "id": ident,
                "task_id": task,
                "family": task.split("[PERSONA:")[0],
                "repetition": sim["trial"],
                "simulation_id": sim["id"],
                "assertion": TARGET,
                "expected_status": True,
                "assert_value": True,
                "met": check["met"],
                "can_send_mms": check["met"],
                "reward": sim["reward_info"]["reward"],
                "blind_turn_to_original_message_index": original,
            }
        )
    assert len(records) == len({r["id"] for r in records}) == 196
    assert {k["id"] for k in keys} == {r["id"] for r in records}
    files = {}
    for name, rows in [("blind.jsonl", records), ("key.jsonl", keys)]:
        path = args.out / name
        contents = encode(sorted(rows, key=lambda row: row["id"]))
        temp = path.with_suffix(".part")
        temp.write_bytes(contents)
        temp.replace(path)
        path.chmod(0o600)
        files[name] = hashlib.sha256(contents).hexdigest()
    stats = {
        "trace_url": TRACE,
        "trace_sha256": TRACE_SHA,
        "files": files,
        "histories": len(keys),
        "families": len({k["family"] for k in keys}),
        "distinct_tasks": len({k["task_id"] for k in keys}),
        "works": sum(k["can_send_mms"] for k in keys),
        "fails": sum(not k["can_send_mms"] for k in keys),
        "families_with_failure": len(
            {k["family"] for k in keys if not k["can_send_mms"]}
        ),
        "public_spoken_turns": sum(len(r["turns"]) for r in records),
        "reward_matches_boolean": sum(k["reward"] == k["can_send_mms"] for k in keys),
        "per_trial": dict(Counter(k["repetition"] for k in keys)),
    }
    (args.out / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
