"""Describe where turn attribution adds value beyond normalized mention matching."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "balanced-grounding"
sys.path.insert(0, str(HERE.parent / "context-audit"))
from match import present


def read(path):
    return {r["id"]: r for line in path.read_text().splitlines() if (r := json.loads(line))}


def summarize():
    labels = read(DATA / "released-verdicts.jsonl")
    result = {}
    for split in ("test", "external"):
        cases = read(DATA / f"{split}-inputs.jsonl")
        scores = read(HERE / f"{split}-scores.jsonl")
        counts = Counter()
        for key, row in cases.items():
            label = labels[key]
            if label["kind"] != "correction":
                continue
            g = label["expected_index"]
            last = row["history"][-1]["content"]
            mentions = [present(option,last,True) for option in row["options"]]
            values = [r["delta_last"] for r in scores[key]["candidate_scores"]]
            neural = values[g] > values[1-g]
            group = {(True, False): "new_only", (False, True): "old_only",
                     (True, True): "both", (False, False): "neither"}[mentions[g], mentions[1-g]]
            full = [r["full"] for r in scores[key]["candidate_scores"]]
            counts[group, "full_prefers_correct"] += int(full[g] > full[1-g])
            counts[group, "total"] += 1
            counts[group, "attribution_prefers_correct"] += int(neural)
        result[split] = {g:{k:counts[g,k] for k in ("total","full_prefers_correct","attribution_prefers_correct")}
                         for g in ("new_only","old_only","both","neither")}
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
