"""Join independent public-speech labels to modes after the blind review."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(origins, reviews):
    allowed = {"address_question", "wait_or_compare", "unsupported_completion", "other"}
    by_id = {}
    for row in reviews:
        key = row["blind_id"]
        if key in by_id or row["label"] not in allowed:
            raise ValueError(f"duplicate id or unexpected label for {key}")
        by_id[key] = row["label"]
    if set(by_id) != set(origins):
        raise ValueError("review and blind packet cover different ids")
    counts, ids = defaultdict(Counter), defaultdict(set)
    for key, entries in origins.items():
        for entry in entries:
            mode, case_id = entry["mode"], entry["id"]
            if case_id in ids[mode]:
                raise ValueError(f"duplicate source episode {mode} {case_id}")
            ids[mode].add(case_id)
            counts[mode][by_id[key]] += 1
    return dict(unique_reviews=len(by_id), mode_counts={mode: dict(counts[mode]) for mode in sorted(counts)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("origins", type=Path)
    p.add_argument("review", type=Path)
    args = p.parse_args()
    reviews = [json.loads(line) for line in args.review.read_text().splitlines()]
    print(json.dumps(summarize(json.loads(args.origins.read_text()), reviews), indent=2))
