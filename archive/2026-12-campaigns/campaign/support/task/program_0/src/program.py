"""Incumbent: return the most recent user turn."""
import sys
import json
for line in sys.stdin:
    row=json.loads(line)
    print(max(i for i,t in enumerate(row['messages'],1) if t['role']=='user'))
