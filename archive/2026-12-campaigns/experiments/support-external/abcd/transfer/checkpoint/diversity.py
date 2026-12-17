"""Count independent spoken scenarios and simple wording patterns without publishing original text."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive = parser.parse_args().archive
    flow = {r["id"]: r for r in map(json.loads, (archive / "selection-key.jsonl").open())}
    ck = archive / "transfer/checkpoint"
    inputs = {r["id"]: r for r in json.loads((ck / "blind.json").read_text())}
    gold = json.loads((ck / "key.json").read_text())
    topics, wording = Counter(), Counter()
    for r in gold:
        src = flow[r["family"]]
        topics[(src["flow"], src["subflow"])] += 1
        text = inputs[r["id"]]["turns"][r["turn"] - 1]["text"]
        matched = re.search(r"\b(work(?:s|ed|ing)?|fix(?:ed)?)\b", text, re.I)
        wording["contains_work_or_fix" if matched else "other"] += 1
    print(json.dumps(dict(episodes=len(gold), scenarios=[
        dict(flow=f, subflow=s, n=n) for (f, s), n in sorted(topics.items())], wording=wording), indent=2))
