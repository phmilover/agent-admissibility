"""Summarize paired decision changes by the independent publisher's topic labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def summarize(archive):
    source_ids = json.loads((archive / "id-map.json").read_text())
    topics = {r["id"]: r["topic"] for r in rows(archive / "source.jsonl")}
    study = archive / "faithfulness"
    output = {r["id"]: r["prediction"]["resolution"] for r in rows(study / "model/native.jsonl")}
    categories = defaultdict(Counter)
    labels = Counter()
    for r in rows(study / "local.jsonl"):
        if r["field"] != "resolution" or r["reason"] != "eligible" or r["a"] != r["b"]:
            continue
        topic = topics[source_ids[r["id"]]]
        group = categories[topic["category"]]
        group["episodes"] += 1
        labels[topic["topic"]] += 1
        for variant, view in r["variants"].items():
            changed = output[view] != r["a"]
            group[variant] += int(changed if variant.startswith("drop") else not changed)
    return dict(unique_source_topics=len(labels), largest_topic=max(labels.values()), categories=categories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(summarize(parser.parse_args().archive), indent=2))
