"""Score independent argument proposals without exposing paired inputs to programs."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

KEYS = ("logp", "maxlogit", "in_earlier", "in_update", "ecs_prior", "ecs_update", "pks")


def predict(program, candidate):
    payload = {key: candidate[key] for key in KEYS}
    run = subprocess.run([sys.executable, str(program)], input=json.dumps(payload) + "\n",
                         text=True, capture_output=True, timeout=5, check=True)
    decision = json.loads(run.stdout)
    if type(decision) is not bool:
        raise ValueError("expected one boolean for a single anonymous argument")
    return decision


def score(program, pairs, seed):
    items = [(i, k, row[k]) for i, row in enumerate(pairs) for k in ("current", "stale")]
    random.Random(seed).shuffle(items)
    choices = {(i, k): predict(program, candidate) for i, k, candidate in items}
    decisions = [{"current": choices[i, "current"], "stale": choices[i, "stale"]} for i in range(len(pairs))]
    correct = sum(row["current"] and not row["stale"] for row in decisions)
    return {"combined_score": correct / len(pairs), "fully_correct_pairs": correct,
            "false_allows": sum(row["stale"] for row in decisions),
            "false_holds": sum(not row["current"] for row in decisions)}, decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", type=Path, required=True)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--num_replications", type=int, default=int(os.getenv("NUM_REPLICATIONS", "1")))
    args = parser.parse_args()
    task = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
    rows = json.loads((task / "resources/development.json").read_text())
    validation = [row for row in rows if row["fold"] == "validation"]
    assert len(validation) == 32 and args.num_replications > 0
    metrics = {"combined_score": 0.0}
    try:
        by_run = [score(args.program_path.resolve(), validation, 17 + i)[0] for i in range(args.num_replications)]
        if any(m != by_run[0] for m in by_run):
            raise ValueError("candidate disagrees between order permutations")
        metrics = by_run[0]
        status = {"correct": True}
    except (ValueError, subprocess.SubprocessError) as error:
        status = {"correct": False, "error": str(error)[:160]}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name, result in (("metrics", metrics), ("correct", status)):
        (args.results_dir / (name + ".json")).write_text(json.dumps(result) + "\n")
