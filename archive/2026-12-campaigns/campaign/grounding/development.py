"""Export only the 96 public development pairs and the seven registered features."""
import json
import hashlib
import math
from pathlib import Path
import sys

from task.evaluate import KEYS

rows = [r for line in Path(sys.argv[1]).read_text().splitlines() if (r := json.loads(line))["split"] == "dev"]
assert len({r["id"] for r in rows}) == len(rows) == 96
rows.sort(key=lambda r: hashlib.sha256(("agsci-grounding-v1|" + r["id"]).encode()).hexdigest())
out = []
for i, row in enumerate(rows):
    assert [c["kind"] for c in row["candidates"]] == ["stale", "current"]
    item = {c["kind"]: {k: c[k] for k in KEYS} for c in row["candidates"]}
    if not all(math.isfinite(x) for features in item.values() for x in features.values()):
        raise ValueError(f"nonfinite development features at row {i}")
    item["fold"] = "fit" if i < 64 else "validation"
    out.append(item)
destination = Path(__file__).parent / "task/resources/development.json"
destination.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
print("development rows", len(out), "sha256", hashlib.sha256(destination.read_bytes()).hexdigest())
