"""Role-only diagnostic for source and status shortcuts introduced by truncation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def shortcut(field, roles):
    if field == "request":
        return "none", None
    final_customer = max(i for i, role in enumerate(roles, 1) if role == "customer")
    return ("failing" if roles[-1] == "customer" else "working"), final_customer


def split_metrics(folder, prefix):
    inputs = json.loads((folder / (prefix + "blind.json")).read_text())
    key = {r["id"]: r for r in json.loads((folder / (prefix + "key.json")).read_text())}
    groups = defaultdict(Counter)
    if {r["id"] for r in inputs} != set(key) or len(inputs) != len(key):
        raise ValueError("unmatched or duplicated inputs")
    for item in inputs:
        answer = key[item["id"]]
        label, turn = shortcut(item["field"], [t["role"] for t in item["turns"]])
        group = groups[answer["field"] + "/" + answer["label"]]
        group["n"] += 1
        group["correct_label"] += int(label == answer["label"])
        group["correct_position"] += int(turn == answer["turn"])
        group["correct_both"] += int((label, turn) == (answer["label"], answer["turn"]))
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    root = parser.parse_args().archive
    print(json.dumps({f"{part}/{prefix or 'main'}": split_metrics(root / part, prefix)
                      for part in ["dev", "test"] for prefix in ["", "extra-"]}, indent=2))
