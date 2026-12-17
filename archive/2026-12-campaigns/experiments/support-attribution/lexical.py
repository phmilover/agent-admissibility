"""Last customer turn mentioning resolution or a requested human review."""
from pathlib import Path
import argparse
import json
import re

PATTERNS = {
    "resolved": r"заработ|работа[ею]|исправ|устран|реш[её]|получ(?:ил|ает|илось)|проблем|ошиб|восстанов|по-прежнему|поломк|неисправ",
    "escalate": r"оператор|сотрудник|специалист|человек|перев[ео]|переда|передай|передав|эскал|обращени|разбирательств",
}


def locate(messages, field):
    relevant = [i for i, turn in enumerate(messages)
                if turn["role"] == "user" and re.search(PATTERNS[field], turn["content"], re.IGNORECASE)]
    return relevant[-1] if relevant else None


def audit(cases, key):
    out = {}
    for field in PATTERNS:
        counts = {"n": 0, "last_user_correct": 0, "last_topic_correct": 0, "topic_abstentions": 0}
        for row in cases:
            data = key[row["id"]]
            expected = data[field + "_turn"] - 1
            messages = row["messages"]
            assert messages[expected]["role"] == "user"
            last = max(i for i, t in enumerate(messages) if t["role"] == "user")
            topic = locate(messages, field)
            counts["n"] += 1
            counts["last_user_correct"] += int(last == expected)
            counts["last_topic_correct"] += int(topic == expected)
            counts["topic_abstentions"] += int(topic is None)
        out[field] = counts
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("key", type=Path)
    opts = p.parse_args()
    cases, key = [list(map(json.loads, path.open())) for path in (opts.cases, opts.key)]
    print(json.dumps(audit(cases, {r["id"]:r for r in key}), indent=2))
