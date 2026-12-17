import json
import sys
for line in sys.stdin:
    json.loads(line)
    print(json.dumps({"verdict":"unknown","evidence":"none"}))
