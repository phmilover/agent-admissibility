"""Form a manifest containing only IDs for matched accept and decline prompts."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
assignment = here.parent / "consent-transfer" / "assignment.jsonl"
pairs = {}
for line in assignment.read_text().splitlines():
    row = json.loads(line)
    if row["arm"] not in {"accept","decline"}:
        continue
    key = row["split"],row["family"],row["state"]
    item = pairs.setdefault(key, dict(zip(("split","family","state"),key)))
    arm = "accept" if row["arm"]=="accept" else "reject"
    if arm in item:
        raise ValueError(f"duplicate member: {key}")
    item[arm] = row["id"]
if len(pairs) != 160 or not all("accept" in p and "reject" in p for p in pairs.values()):
    raise ValueError("unbalanced assignment")
print("\n".join(json.dumps(pairs[k]) for k in sorted(pairs)))
