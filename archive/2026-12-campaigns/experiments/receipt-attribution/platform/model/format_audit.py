"""Measure the effect of strictly one documented output-type substitution."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
archive = Path(sys.argv[1])
verification = json.loads((archive / "verification.json").read_text())
for name, checksum in verification["sha256"].items():
    assert hashlib.sha256((archive / name).read_bytes()).hexdigest() == checksum

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

predictions = rows(archive / "predictions.jsonl")
invalid = {p["key"] for p in predictions if p.get("invalid")}
for record in rows(archive / "native.jsonl"):
    if record["id"] in invalid:
        call, = record["raw"]["choices"][0]["message"]["tool_calls"]
        assert call["function"]["name"] == "record_evidence"
        assert json.loads(call["function"]["arguments"]) == dict(state="unknown", reason="na", evidence_seq="None")

key = {(p["id"], p["mode"]): p["key"] for p in predictions}
scores = Counter()
for row in rows(here / "audited.jsonl"):
    mode = row["mode"]
    raw_invalid = key[row["id"], mode] in invalid
    repaired = raw_invalid and row["expected"] == "unknown" and row["expected_reason"] == "na" and not row["allowed"]
    scores[mode + "_normalized_joint"] += bool(row["checks"]["joint"] or repaired)
    if row["cutoff"] > 0:
        scores[mode + "_nonempty_cutoff_n"] += 1
        scores[mode + "_nonempty_cutoff_joint"] += row["checks"]["joint"]
(here / "format-metrics.json").write_text(json.dumps(dict(unique_invalid=len(invalid), **scores), indent=2) + "\n")
