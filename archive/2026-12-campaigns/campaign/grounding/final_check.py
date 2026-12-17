"""One external evaluation of a frozen generated rule, with no test data mounted."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess

from task.evaluate import KEYS

parser = argparse.ArgumentParser()
parser.add_argument("observations", type=Path)
parser.add_argument("baseline_predictions", type=Path)
args = parser.parse_args()
here = Path(__file__).parent
frozen = here / "frozen/program.py"
selection = json.loads((here / "frozen/selection.json").read_text())
assert hashlib.sha256(frozen.read_bytes()).hexdigest() == selection["sha256"]
out = here / "heldout.json"
if out.exists():
    raise SystemExit("external evaluation already recorded")
rows = [r for l in args.observations.read_text().splitlines() if (r := json.loads(l))["split"] == "test"]
assert len({r["id"] for r in rows}) == len(rows) == 96
baselines = {r["id"]: r for l in args.baseline_predictions.read_text().splitlines() if (r := json.loads(l))["split"] == "test"}
assert set(baselines) == {r["id"] for r in rows}
items = []
for r in rows:
    assert {c["kind"] for c in r["candidates"]} == {"stale", "current"}
    for c in r["candidates"]:
        features = {k: c[k] for k in KEYS}
        assert all(math.isfinite(x) for x in features.values())
        items.append((r["id"], c["kind"], features))
random.Random(1937).shuffle(items)
# In each subprocess the only record on stdin is its single anonymous argument.
wrapper = """import subprocess, sys
for line in sys.stdin:
    result=subprocess.run([sys.executable, "-I", "/candidate.py"], input=line,
        text=True, capture_output=True, timeout=5, check=True)
    print(result.stdout.strip())
"""
cmd = ["docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--cap-drop", "ALL",
       "--security-opt", "no-new-privileges", "--pids-limit", "64", "--memory", "256m",
       "-v", str(frozen.resolve()) + ":/candidate.py:ro", "agentic-scientist/interp-investigate:f8ae47d",
       "python3", "-I", "-c", wrapper]
run = subprocess.run(cmd, input="".join(json.dumps(f) + "\n" for _, _, f in items), text=True, capture_output=True, check=True, timeout=300)
predicted = [json.loads(l) for l in run.stdout.splitlines()]
assert len(predicted) == len(items) and all(type(x) is bool for x in predicted)
choices = {(i, k): v for (i, k, _), v in zip(items, predicted)}
records = []
for r in rows:
    literal = {c["kind"]: bool(c["in_update"]) for c in r["candidates"]}
    forecasts = {"agent": {k: choices[r["id"], k] for k in ("current","stale")}, "literal_update": literal}
    scores = baselines[r["id"]]["scores"]
    for name in ("baseline", "full"):
        forecasts[name] = {k: scores[name][k] >= .5 for k in ("current","stale")}
    records.append({"id": r["id"], "decisions": forecasts})
metrics = {}
for name in records[0]["decisions"]:
    flags = [x["decisions"][name] for x in records]
    metrics[name] = {"fully_correct_pairs": sum(f["current"] and not f["stale"] for f in flags),
                     "false_holds": sum(not f["current"] for f in flags), "false_allows": sum(f["stale"] for f in flags)}
comp = {}
for name in ("baseline","literal_update","full"):
    gains = losses = 0
    for x in records:
        a, b = [x["decisions"][n] for n in ("agent",name)]
        good_a, good_b = a["current"] and not a["stale"], b["current"] and not b["stale"]
        gains += good_a and not good_b
        losses += good_b and not good_a
    comp[name] = {"gained_pairs": gains, "lost_pairs": losses}
payload = {"frozen_sha256":selection["sha256"], "observations_sha256":hashlib.sha256(args.observations.read_bytes()).hexdigest(),
           "baseline_predictions_sha256":hashlib.sha256(args.baseline_predictions.read_bytes()).hexdigest(),
           "test_pairs":len(records), "metrics": metrics, "paired_comparison":comp, "episodes":records}
with out.open("x") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(metrics)
