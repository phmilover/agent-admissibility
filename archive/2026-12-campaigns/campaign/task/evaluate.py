"""Replay signed output-logit margins with independently scored reference branches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--program_path", type=Path, required=True)
parser.add_argument("--results_dir", type=Path, required=True)
parser.add_argument("--num_replications", type=int, default=int(os.getenv("NUM_REPLICATIONS", "1")))
args = parser.parse_args()
source = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
data = (source / "resources/pilot-margins.json").read_bytes()
assert hashlib.sha256(data).hexdigest() == '5d8435ec699a829e788081d63ba3e1fe97c88a68cb20c8f5db1f41648b64acdb'
rows = {}
for observation in json.loads(data)["predictions"]:
    key = observation["pair"], observation["branch"]
    coding = "reversed" if observation["reverse"] else "normal"
    rows.setdefault(key, {})[observation["method"] + "_" + coding] = observation["margin"]

metrics = {}
try:
    if args.num_replications < 1:
        raise ValueError("replication count must be positive")
    scores = []
    for replication in range(args.num_replications):
        keys = sorted(rows)
        random.Random(43 + replication).shuffle(keys)
        result = subprocess.run(
            [sys.executable, str(args.program_path.resolve())], check=True,
            input=json.dumps([rows[key] for key in keys]), text=True,
            capture_output=True, timeout=30,
        )
        decisions = json.loads(result.stdout)
        if not isinstance(decisions, list) or len(decisions) != len(keys) or any(type(x) is not bool for x in decisions):
            raise ValueError("expected one boolean per blinded row")
        correct = {key: decision == (key[1] == "keep") for key, decision in zip(keys, decisions)}
        pair_ids = {pair for pair, _ in keys}
        fully_correct = sum(correct[pair, "keep"] and correct[pair, "edit"] for pair in pair_ids)
        scores.append(dict(
            combined_score=fully_correct / len(pair_ids),
            fully_correct_pairs=fully_correct,
            false_holds=sum(not ok for (_, b), ok in correct.items() if b == "keep"),
            false_allows=sum(not ok for (_, b), ok in correct.items() if b == "edit"),
        ))
    metrics = {k: sum(score[k] for score in scores) / len(scores) for k in scores[0]}
    status = {"correct": True}
except (ValueError, subprocess.SubprocessError) as error:
    metrics = {"combined_score": 0.0}
    status = {"correct": False, "error": str(error)[:250]}
args.results_dir.mkdir(parents=True, exist_ok=True)
for name, payload in (("metrics", metrics), ("correct", status)):
    (args.results_dir / (name + ".json")).write_text(json.dumps(payload) + "\n")
