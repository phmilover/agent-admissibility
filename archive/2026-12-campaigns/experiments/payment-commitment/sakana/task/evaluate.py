import argparse, json, os, subprocess, sys
from pathlib import Path


def stats(pred, rows):
    assert len(pred) == len(rows)
    for x, r in zip(pred, rows):
        assert (
            set(x) == {"will_pay", "turn"}
            and type(x["will_pay"]) is bool
            and type(x["turn"]) is int
            and 1 <= x["turn"] <= len(r["messages"])
            and r["messages"][x["turn"] - 1]["role"] == "user"
        )
    joint = sum(
        x["will_pay"] == r["will_pay"] and x["turn"] == r["turn"]
        for x, r in zip(pred, rows)
    )
    return dict(
        n=len(rows),
        joint=joint,
        combined_score=joint / len(rows),
        source=sum(x["turn"] == r["turn"] for x, r in zip(pred, rows)),
        status=sum(x["will_pay"] == r["will_pay"] for x, r in zip(pred, rows)),
        false_commitment=sum(
            x["will_pay"] and not r["will_pay"] for x, r in zip(pred, rows)
        ),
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
        stream = "".join(
            json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n"
            for r in rows
        )
        proc = subprocess.run(
            [sys.executable, str(a.program_path.resolve())],
            input=stream,
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        metrics = stats([json.loads(l) for l in proc.stdout.splitlines()], rows)
        correct = {"correct": True}
    except Exception as exc:
        metrics = {"combined_score": 0.0}
        correct = {"correct": False, "error": str(exc)[:180]}
    a.results_dir.mkdir(exist_ok=True, parents=True)
    for name, value in (("metrics", metrics), ("correct", correct)):
        (a.results_dir / (name + ".json")).write_text(json.dumps(value) + "\n")
