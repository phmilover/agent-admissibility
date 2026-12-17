"""Incumbent: accept if the latest user utterance contains the proposed value."""
import json
import sys

for line in sys.stdin:
    row = json.loads(line)
    print(json.dumps(bool(row["in_update"])))
