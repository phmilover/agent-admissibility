"""Diagnostic paired ranking, not a thresholded decision rule."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def similarity(question, reply):
    q = Counter(re.findall(r"[a-z0-9]+", question.lower()))
    r = Counter(re.findall(r"[a-z0-9]+", reply.lower()))
    return 2 * sum((q & r).values()) / (q.total() + r.total())


def rank(rows):
    results = []
    for row in rows:
        a = similarity(row["question"], row["keep"])
        b = similarity(row["question"], row["edit"])
        results.append({"case": row["case"], "keep": a, "edit": b,
                        "rank": "correct" if a > b else "tie" if a == b else "wrong"})
    return {"counts": dict(Counter(r["rank"] for r in results)), "rows": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    args = p.parse_args()
    lines = args.source.read_text().splitlines()
    if args.source.suffix == ".md":
        rows = [dict(zip(("case", "question", "keep", "edit"), line.strip("|").strip().split(" | ")))
                for line in lines if re.match(r"^\| \d+ \|", line)]
    else:
        rows = [json.loads(line) for line in lines]
    print(json.dumps(rank(rows), indent=2))
