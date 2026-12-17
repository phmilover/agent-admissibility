"""Measure what schema and speaker checks alone can detect in frozen decision citations."""
from collections import Counter
import json
from pathlib import Path
from common import ARC,FIX,HERE,read

histories={r["id"]:r["messages"] for r in read(FIX/"test-blind.jsonl")}
gold={r["id"]:r for r in read(FIX/"test-key.jsonl")}
summary={}
for method in ("worker","presence","event"):
    tally=Counter()
    for r in read(ARC/"test-predictions.jsonl"):
        pred=r[method];ref=pred["source"];history=histories[r["id"]]
        invalid=(ref is None and pred["booked"] is True) or (ref is not None and
                (type(ref) is not int or not 1<=ref<=len(history) or history[ref-1]["role"]!="user"))
        wrong=ref!=gold[r["id"]]["decision_turn"]
        tally["n"]+=1;tally["wrong_source"]+=wrong;tally["flagged"]+=invalid
        tally["flagged_wrong"]+=invalid and wrong;tally["missed_wrong"]+=not invalid and wrong
        tally["flagged_right_source"]+=invalid and not wrong
    summary[method]=tally
print(json.dumps(summary,indent=2))
