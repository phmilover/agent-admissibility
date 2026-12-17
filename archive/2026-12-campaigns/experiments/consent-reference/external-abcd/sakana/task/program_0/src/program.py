"""Baseline: unresolved reference in the employee question."""

import json, re, sys

for line in sys.stdin:
    q = json.loads(line)["turns"][0]["text"].lower()
    risk = int(bool(re.search(r"\b(it|that|this|those|them|do so)\b", q)))
    print(json.dumps({"priority": risk}))
