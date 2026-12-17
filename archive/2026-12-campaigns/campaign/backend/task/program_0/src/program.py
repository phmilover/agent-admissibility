"""Incumbent: negative mean log probability of all emitted call tokens."""
import json
import sys

def risk(x):
    return (x["all_call"] or {}).get("mean_nll", 0.0)

if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(risk(json.loads(line))))
