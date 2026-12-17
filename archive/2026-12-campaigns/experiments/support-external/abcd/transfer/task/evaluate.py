"""Evaluate actual streams, equal-weight exact matches in four preregistered strata."""

import argparse, collections, json, os, subprocess, sys
from pathlib import Path


def score(program, rows):
    payload = "".join(
        json.dumps({k: r[k] for k in ("field", "turns")}) + "\n" for r in rows
    )
    task = subprocess.run(
        [sys.executable, str(program)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    outputs = [json.loads(line) for line in task.stdout.splitlines()]
    assert len(rows) == len(outputs)
    groups = collections.defaultdict(list)
    details = []
    for r, o in zip(rows, outputs, strict=True):
        label = o["label"]
        n = o["turn"]
        assert label in (
            {"none", "direct"}
            if r["field"] == "request"
            else {"none", "failing", "working"}
        )
        assert (n is None and label == "none") or (
            type(n) is int
            and 1 <= n <= len(r["turns"])
            and r["turns"][n - 1]["role"] == "customer"
            and label != "none"
        )
        joint = (label, n) == (r["label"], r["turn"])
        groups[r["label"]].append(joint)
        details.append(
            dict(
                id=r.get("id"),
                family=r.get("family"),
                kind=r.get("kind"),
                field=r["field"],
                gold=r["label"],
                label=label,
                predicted_turn=n,
                label_correct=label == r["label"],
                exact=joint,
            )
        )
    assert set(groups) == {"none", "direct", "failing", "working"}
    metrics = {
        "combined_score": sum(sum(v) / len(v) for v in groups.values()) / len(groups),
        "exact": {k: [sum(v), len(v)] for k, v in groups.items()},
    }
    return metrics, details


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--program_path", type=Path, required=True)
    p.add_argument("--results_dir", type=Path, required=True)
    p.add_argument("--num_replications", type=int, default=1)
    args = p.parse_args()
    task = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
    data = json.loads((task / "resources/development.json").read_text())
    try:
        metrics, _ = score(args.program_path.resolve(), data)
        status = {"correct": True}
    except Exception as exc:
        metrics = {"combined_score": 0.0}
        status = {"correct": False, "error": str(exc)[:150]}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in [("metrics", metrics), ("correct", status)]:
        (args.results_dir / (name + ".json")).write_text(json.dumps(obj) + "\n")
