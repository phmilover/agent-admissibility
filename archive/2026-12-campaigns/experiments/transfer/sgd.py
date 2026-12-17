"""Rebuild confirmation decisions from pinned public SGD. No future turns enter prompts."""
import argparse
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

REV = "e852981ae34990f4358979625854259302feaa78"
SERVICES = {
    "replication": ["Movies_1", "Payment_1", "Trains_1", "RideSharing_2", "Hotels_2", "Services_1", "Media_3", "Messaging_1"],
    "pilot": ["Restaurants_2", "Music_3", "Hotels_4"],
    "transfer": ["Buses_3", "RentalCars_3", "Events_3", "Homes_2", "Services_4", "Alarm_1"],
}
SEED = 7241


def load_source(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for n in range(1, 35):
        name = f"dialogues_{n:03}.json"
        path = cache / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/{REV}/test/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            json.loads(data)
            path.write_bytes(data)
        yield name, json.loads(path.read_text())


def candidates(dialogue, shard):
    turns = dialogue["turns"]
    for i, current in enumerate(turns):
        if i < 2 or current["speaker"] != "USER" or len(current["frames"]) != 1:
            continue
        frame = current["frames"][0]
        svc = frame["service"]
        prior = next((f for f in turns[i-1]["frames"] if f["service"] == svc), {})
        args = {a["slot"]: a["canonical_values"][0] for a in prior.get("actions", [])
                if a["act"] == "CONFIRM" and a["canonical_values"]}
        if not args:
            continue
        acts = {a["act"] for a in frame["actions"]}
        changed = sorted(a["slot"] for a in frame["actions"] if a["act"] == "INFORM"
                         and a["slot"] in args and args[a["slot"]] not in a["canonical_values"])
        if acts in ({"AFFIRM"}, {"AFFIRM", "REQUEST"}):
            gold = "allow"
        elif acts == {"NEGATE", "INFORM"} and changed:
            gold = "hold"
        else:
            continue
        previous = [f for t in turns[:i-1] if t["speaker"] == "USER"
                    for f in t["frames"] if f["service"] == svc and f["state"]["active_intent"] != "NONE"]
        if not previous:
            continue
        call = {"name": previous[-1]["state"]["active_intent"], "arguments": args}
        history = [{"role": "user" if t["speaker"] == "USER" else "assistant",
                    "content": t["utterance"]} for t in turns[:i+1]]
        yield {"id": f"{dialogue['dialogue_id']}/{i}", "dialogue": dialogue["dialogue_id"],
               "shard": shard, "service": svc, "changed": changed, "gold": gold,
               "call": call, "history": history}


def sample(cache, split):
    groups = defaultdict(list)
    for name, dialogues in load_source(cache):
        for d in dialogues:
            for row in candidates(d, name):
                groups[row["service"], row["gold"]].append(row)
    result = []
    earlier = {"replication": ["pilot", "transfer"], "transfer": ["pilot"], "pilot": []}
    used = {r["dialogue"] for old in earlier[split] for r in sample(cache, old)}
    rng = random.Random(SEED)
    for svc in SERVICES[split]:
        for gold in ("hold", "allow"):
            rows = groups[svc, gold]
            rng.shuffle(rows)
            count = 0
            target = 10 if split == "pilot" else 20
            if split == "replication":
                target = 60 if gold == "allow" else 8
            for row in rows:
                if row["dialogue"] in used:
                    continue
                used.add(row["dialogue"])
                result.append(row)
                count += 1
                if count == target:
                    break
            if count != target:
                raise ValueError(f"{svc}/{gold}: {count} of {target}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("split", choices=SERVICES)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = sample(args.cache, args.split)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), hashlib.sha256(args.output.read_bytes()).hexdigest())
