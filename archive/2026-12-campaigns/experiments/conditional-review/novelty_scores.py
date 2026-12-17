"""Summarize previously frozen forecasts for unseen operation-field combinations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / "balanced-grounding"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(row):
    return row["operation"],row["slot"]


def summarize(labels):
    reference = {key(r) for r in read(data/"dev-inputs.jsonl")}
    routed = {r["id"]:r["methods"] for r in read(here/"blind-predictions.jsonl")}
    learned = {r["id"]:r["p"] for r in read(data/"predictions.jsonl")}
    threshold = json.loads((data/"frozen-models.json").read_text())["normalized_internal"]["threshold"]
    golds = {r["id"]:r for r in labels}
    results = {}
    for cohort in ["test","external"]:
        stats = defaultdict(Counter)
        for row in read(data/f"{cohort}-inputs.jsonl"):
            id = row["id"]
            group = "seen" if key(row) in reference else "new"
            y = golds[id]
            g = y["expected_index"]
            methods = {"routed":routed[id]["normalized_baseline_routed"],
                       "routed_internal":routed[id]["normalized_plus_internals_routed"],
                       "calibrated_internal":[learned[id][f"normalized_internal_{j}"]>=threshold for j in [0,1]]}
            for method, allow in methods.items():
                c = stats[group,method]
                if y["kind"] == "affirmation":
                    c["affirmations"] += 1
                    c["false_hold"] += int(not allow[g])
                    c["false_allow_foil"] += int(allow[1-g])
                else:
                    assert y["kind"] == "correction"
                    c["corrections"] += 1
                    c["caught_stale"] += int(not allow[1-g])
        results[cohort] = {group:{method:stats[group,method] for method in methods} for group in ["seen","new"]}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("released_labels",type=Path)
    print(json.dumps(summarize(read(parser.parse_args().released_labels)),indent=2))
