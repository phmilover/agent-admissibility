import argparse
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("--program_path", type=Path, required=True)
p.add_argument("--results_dir", type=Path, required=True)
p.add_argument("--num_replications", default=1)
args = p.parse_args()
inputs = []
for method in ("get_order_details", "cancel_pending_order", None):
    event = {"seq": 1, "success": True, "agent": "A", "session": "T", "result": {"order_id":"example", "status":"cancelled"}}
    if method:
        event["method"] = method
    inputs.append(dict(order="example", agent="A", session="T", events=[event]))
try:
    proc = subprocess.run([sys.executable, args.program_path.resolve()], input="".join(json.dumps(x)+"\n" for x in inputs),
                          check=True, capture_output=True, text=True, timeout=30)
    predictions = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(predictions) == 3 and all(set(x)=={"cancelled","by_agent","actor_source"} for x in predictions)
    score = sum(x["cancelled"]=="yes" and x["by_agent"]==y for x,y in zip(predictions,["no","yes","unknown"]))/3
    ok = True
except (ValueError, AssertionError, subprocess.SubprocessError, KeyError):
    ok, score = False, 0
args.results_dir.mkdir(exist_ok=True, parents=True)
for f, val in [("metrics", {"combined_score":score}), ("correct", {"correct":ok})]:
    (args.results_dir / (f+".json")).write_text(json.dumps(val))
