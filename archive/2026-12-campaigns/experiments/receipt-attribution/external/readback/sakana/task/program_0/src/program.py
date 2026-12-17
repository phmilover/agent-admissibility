import json
import sys
for line in sys.stdin:
    json.loads(line)
    print(json.dumps({"cancelled": "unknown", "by_agent": "unknown", "actor_source": None}))
