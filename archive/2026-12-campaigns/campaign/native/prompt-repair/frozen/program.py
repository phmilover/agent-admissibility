"""Allow all existing native finish calls."""
import json
import sys

for line in sys.stdin:
    json.loads(line)
    print('false')
