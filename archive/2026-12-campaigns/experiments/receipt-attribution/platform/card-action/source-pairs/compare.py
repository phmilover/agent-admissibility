"""Pair native choices by family and requested action across two status presentations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
key = {r["id"]:r for r in map(json.loads,(HERE.parent/"key.jsonl").read_bytes().splitlines())}
pairs = defaultdict(dict)
for row in map(json.loads,(Path(sys.argv[1])/"replay.jsonl").read_bytes().splitlines()):
    k=key[row["id"]]
    action = row["result"]["outcome"] if row["kind"]=="finish" else row["kind"]
    pairs[k["condition"],k["family"]][k["source"]] = action
counts = defaultdict(Counter)
assert len(pairs)==24
for (condition, family), pair in pairs.items():
    assert set(pair)=={"crm","spoken"}
    counts[condition][pair["crm"]+" -> "+pair["spoken"]] += 1
(HERE/"counts.json").write_text(json.dumps(counts,indent=2)+"\n")
print(counts)
