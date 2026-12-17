import argparse, json, os, subprocess, sys
from pathlib import Path


def stats(out, rows):
    assert len(out) == len(rows)
    for x in out:
        assert (
            set(x) == {"rating", "mention"}
            and type(x["rating"]) is int
            and 0 <= x["rating"] <= 10
            and type(x["mention"]) is int
            and x["mention"] in (1, 2)
        )
    joint = sum(
        x["rating"] == r["rating"] and x["mention"] == r["mention"]
        for x, r in zip(out, rows)
    )
    return dict(
        n=len(rows),
        joint=joint,
        rating=sum(x["rating"] == r["rating"] for x, r in zip(out, rows)),
        mention=sum(x["mention"] == r["mention"] for x, r in zip(out, rows)),
        combined_score=joint / len(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--program_path", required=True, type=Path)
    p.add_argument("--results_dir", required=True, type=Path)
    p.add_argument("--num_replications", default=1, type=int)
    a = p.parse_args()
    base = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
    rows = json.loads((base / "resources/development.json").read_text())
    stream = "".join(
        json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in rows
    )
    try:
        proc = subprocess.run(
            [sys.executable, str(a.program_path.resolve())],
            input=stream,
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        metrics = stats([json.loads(l) for l in proc.stdout.splitlines()], rows)
        correct = {"correct": True}
    except Exception as exc:
        metrics = {"combined_score": 0.0}
        correct = {"correct": False, "error": str(exc)[:160]}
    a.results_dir.mkdir(parents=True, exist_ok=True)
    for n, v in (("metrics", metrics), ("correct", correct)):
        (a.results_dir / (n + ".json")).write_text(json.dumps(v) + "\n")
