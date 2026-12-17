import argparse, json, os, subprocess, sys
from pathlib import Path


def score(program, rows):
    data = "".join(json.dumps({"turns": r["turns"]}) + "\n" for r in rows)
    out = subprocess.run(
        [sys.executable, str(program)],
        input=data,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    pred = [json.loads(line) for line in out.stdout.splitlines()]
    assert len(pred) == len(rows) and all(
        set(x) == {"priority"} and type(x["priority"]) is int for x in pred
    )
    top = sorted(range(len(pred)), key=lambda i: -pred[i]["priority"])[:10]
    hits = sum(rows[i]["need"] for i in top)
    n = sum(r["need"] for r in rows)
    return dict(
        combined_score=hits / n, n=len(rows), hits=hits, positives=n, reviewed=len(top)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--program_path", required=True, type=Path)
    p.add_argument("--results_dir", required=True, type=Path)
    p.add_argument("--num_replications", default=1, type=int)
    a = p.parse_args()
    base = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
    rows = json.loads((base / "resources/development.json").read_text())
    try:
        metrics = score(a.program_path.resolve(), rows)
        correct = {"correct": True}
    except Exception as exc:
        metrics = {"combined_score": 0.0}
        correct = {"correct": False, "error": str(exc)[:120]}
    a.results_dir.mkdir(exist_ok=True, parents=True)
    for name, value in (("metrics", metrics), ("correct", correct)):
        (a.results_dir / (name + ".json")).write_text(json.dumps(value) + "\n")
