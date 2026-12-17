"""Harness scorer. The candidate sees just the role-labeled anonymous utterances."""

import argparse, json, os, subprocess, sys
from pathlib import Path


def run(program, rows):
    data = "".join(
        json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in rows
    )
    call = subprocess.run(
        [sys.executable, str(program)],
        input=data,
        text=True,
        capture_output=True,
        check=True,
        timeout=40,
    )
    pred = [json.loads(line) for line in call.stdout.splitlines()]
    assert len(pred) == len(rows)
    for p in pred:
        assert (
            set(p) == {"object", "decision"}
            and p["object"] in ("product", "information", "address")
            and p["decision"] in ("accepted", "declined", "undecided")
        )
    return pred


def score(pred, rows):
    return {
        "combined_score": sum(
            (p["object"], p["decision"]) == (r["object"], r["decision"])
            for p, r in zip(pred, rows, strict=True)
        )
        / len(rows),
        "n": len(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--program_path", type=Path, required=True)
    p.add_argument("--results_dir", type=Path, required=True)
    p.add_argument("--num_replications", type=int, default=1)
    args = p.parse_args()
    base = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
    rows = json.loads((base / "resources/development.json").read_text())
    try:
        metrics = score(run(args.program_path.resolve(), rows), rows)
        status = {"correct": True}
    except Exception as e:
        metrics = {"combined_score": 0.0, "n": len(rows)}
        status = {"correct": False, "error": str(e)[:160]}
    args.results_dir.mkdir(exist_ok=True, parents=True)
    for name, value in [("metrics", metrics), ("correct", status)]:
        (args.results_dir / (name + ".json")).write_text(json.dumps(value) + "\n")
