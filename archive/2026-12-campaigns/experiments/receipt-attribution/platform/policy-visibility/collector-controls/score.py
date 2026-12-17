"""Score the fixed corpus, keeping date and neutral controls separate."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def evaluate(path):
    gold=read(Path(__file__).with_name("inputs.jsonl"))
    predictions=read(path)
    assert len(predictions)==len(gold)==26
    assert [r["id"] for r in predictions]==[r["id"] for r in gold]
    cells=defaultdict(Counter)
    pairs=defaultdict(list)
    calls=Counter()
    for truth,pred in zip(gold,predictions):
        field=truth["field"]
        group=field if field in ("neutral","missed_payment_date") else "money"
        match="match" if truth["match"] else "mismatch"
        action="error" if "error" in pred else ("flag" if pred["flag"] else "pass")
        cells[group][match+"_"+action]+=1
        calls.update(w["schema"] for w in pred["wire"])
        if action!="error":
            assert [w["schema"] for w in pred["wire"]]==(["Violates","Rebuke"] if action=="flag" else ["Violates"])
            assert all(w["alias"]=="qwen3.8-27b" for w in pred["wire"])
        if group=="money":
            pairs[truth["id"].rsplit("-",1)[0]].append((action,truth["match"]))
    strict=sum(sorted(v)==[("flag",False),("pass",True)] for v in pairs.values())
    return dict(cells=cells,money_pairs=len(pairs),strict_money_pairs=strict,wire=calls,
                valid=sum("error" not in p for p in predictions),
                seconds=round(sum(p["elapsed_seconds"] for p in predictions),3),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("predictions",type=Path)
    print(json.dumps(evaluate(parser.parse_args().predictions),indent=2,sort_keys=True))
