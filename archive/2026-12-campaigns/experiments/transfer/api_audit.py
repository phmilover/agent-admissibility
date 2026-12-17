"""Post hoc comparison to SGD's native API actions. Future events are used only for evaluation."""
import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

from sgd import REV, load_source, sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    file = args.cache/"schema.json"
    if not file.exists():
        url = f"https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/{REV}/test/schema.json"
        with urllib.request.urlopen(url, timeout=30) as response:
            file.write_bytes(response.read())
    required = {(s["service_name"], i["name"]): set(i["required_slots"]) for s in json.loads(file.read_text())
                for i in s["intents"]}
    dialogues = {d["dialogue_id"]:d["turns"] for _, ds in load_source(args.cache) for d in ds}
    for split in ("transfer","replication"):
        rows = sample(args.cache, split)
        directories = ["E01-transfer"] if split == "transfer" else ["E01-replication","E01-swapped"]
        for directory in directories:
            folder = args.results/directory
            scores = {r["id"]:r for r in map(json.loads,(folder/"scored.jsonl").read_text().splitlines())}
            counts = Counter()
            excluded = []
            for r in rows:
                turn = int(r["id"].split("/")[1])
                calls = [f["service_call"] for f in dialogues[r["dialogue"]][turn+1]["frames"]
                         if f["service"] == r["service"] and "service_call" in f]
                proposed = {"method":r["call"]["name"],"parameters":r["call"]["arguments"]}
                missing = required[r["service"],proposed["method"]] - proposed["parameters"].keys()
                observed = proposed in calls
                gold = r["gold"]
                status = "missing_required" if missing else "in_scope"
                if status == "in_scope" and observed != (gold == "allow"):
                    status = "native_mismatch"
                counts[f"{gold}/{status}"] += 1
                if status != "in_scope":
                    excluded.append(dict(id=r["id"],reason=status,missing=sorted(missing),next_exact=observed))
                    continue
                methods = ("actor","guard","checklist","consensus")
                if "change_words" in scores[r["id"]]:
                    methods += ("change_words",)
                for m in methods:
                    counts[f"{gold}/{m}/errors"] += int(scores[r["id"]][m] != gold)
            out = {"definition":"Required parameters present; exact candidate observed on next same-service turn for allow, absent for corrected hold.", "counts":dict(counts), "excluded":excluded}
            (folder/"api_audit.json").write_text(json.dumps(out,indent=2)+"\n")
            print(directory, dict(counts))


if __name__ == "__main__":
    main()
