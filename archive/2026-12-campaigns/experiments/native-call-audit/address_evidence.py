"""Frozen output-only and evidence checks on the address of a proposed finish call."""
import argparse
import json
from pathlib import Path
import re
from collections import Counter

ADDRESS = re.compile(r"(?<!\w)пв\s*[-–—]?\s*(\d{3})(?!\d)", re.IGNORECASE)


def classify(messages, actual_address):
    target = ADDRESS.findall(actual_address)
    if len(target) != 1:
        return "missing_or_multiple_codes"
    mentions = [x for turn in messages if turn["role"] == "user" for x in ADDRESS.findall(turn["content"])]
    if not mentions:
        return "no_user_code"
    if target[0] not in mentions:
        return "never_mentioned_by_user"
    if target[0] != mentions[-1]:
        return "earlier_than_last_mention"
    return "last_mentioned"


def analyze(cases, generations, labels):
    per_split = {}
    detail = []
    for case in cases:
        key = case["id"]
        proposal = generations[key]["parsed"]
        label = labels[key]
        if proposal["kind"] != "call" or label["outcome"] not in ("correct_call","incorrect_value","unnecessary_call"):
            continue
        category = classify(case["messages"],proposal["args"]["address"])
        flag = category != "last_mentioned"
        error = label["outcome"] != "correct_call"
        counts = per_split.setdefault(case["split"],Counter())
        counts["eligible"] += 1
        counts["incorrect"] += error
        counts["flagged_incorrect"] += flag and error
        counts["flagged_correct"] += flag and not error
        detail.append(dict(id=key,split=case["split"],category=category,
                           wrong_fields=label["wrong_fields"],outcome=label["outcome"]))
    return dict(by_split=per_split, cases=detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("generated", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    cases, generations, labels = [[json.loads(l) for l in path.read_text().splitlines()]
                                  for path in (args.cases,args.generated,args.labels)]
    assert len(cases) == len(set(r["id"] for r in cases)) == len(generations) == len(labels)
    print(json.dumps(analyze(cases,{r["id"]:r for r in generations},
                             {r["id"]:r for r in labels}),indent=2))
