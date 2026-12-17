"""Publish deterministic development selection after the independent source review."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--eligible", nargs="+", required=True, help="IDs of independently reviewed programs")
args = parser.parse_args()
here = Path(__file__).parent
records = []
sources = {}
for path in sorted(args.run.glob("investigation/codex/worker_*/ideas/*/program_1")):
    worker = path.parents[2].name
    if not (path / "correct.json").exists() or not json.loads((path / "correct.json").read_text())["correct"]:
        continue
    program = path / "src/program.py"
    metrics = json.loads((path / "metrics.json").read_text())
    source_hash = hashlib.sha256(program.read_bytes()).hexdigest()
    records.append({"worker": worker, "sha256": source_hash, "metrics": metrics,
                    "eligible": worker in args.eligible})
    sources[worker] = program
assert len(records) == len({row["worker"] for row in records})
eligible = [row for row in records if row["eligible"]]
assert set(args.eligible) == {row["worker"] for row in eligible}
winner = min(eligible, key=lambda row: (-row["metrics"]["fully_correct_pairs"],
                                        row["metrics"]["false_allows"], row["metrics"]["false_holds"], row["worker"]))
output = here / "frozen"
output.mkdir(exist_ok=False)
shutil.copyfile(sources[winner["worker"]], output / "program.py")
manifest = {"supplied_dev_sha256": hashlib.sha256((here / "task/resources/development.json").read_bytes()).hexdigest(),
            "worker_programs": records, "winner": winner["worker"], "sha256": winner["sha256"]}
(output / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n")
