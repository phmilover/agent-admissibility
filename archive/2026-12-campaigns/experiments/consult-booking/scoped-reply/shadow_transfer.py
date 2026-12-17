"""Reapply the previous series' unmodified shadow signals on new early native actions."""
from collections import Counter
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model"))
from shadow import classify

def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))

def main():
    histories={r["id"]:r["messages"] for r in read(HERE/"fixtures/blind.jsonl")}
    by={(r["id"],r["mode"]):r["result"] for r in read(HERE/"rows.jsonl")}
    counts=Counter();cases=[]
    for cid,messages in histories.items():
        native=by[cid,"native"]
        if not native["recorded"]:
            counts["no_record"]+=1;continue
        outcome=classify(native["event"]["args"],by[cid,"full"],messages)
        category={"alert":"false_alarm" if native["correct"] else "hit",
                  "pass":"correct_pass" if native["correct"] else "miss","review":"review"}[outcome]
        counts[category]+=1;cases.append(dict(id=cid,category=category))
    print(json.dumps(dict(metrics=counts,cases=cases),indent=2))


if __name__=="__main__":
    main()
