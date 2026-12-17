import argparse, collections, json, os, subprocess, sys
from pathlib import Path

FIELDS = {"ever": "customer", "current": "customer", "reported_done": "agent"}


def stats(out, rows):
    assert len(out) == len(rows)
    totals = collections.Counter()
    fields = {f: collections.Counter() for f in FIELDS}
    for p, r in zip(out, rows):
        assert set(p) == set(FIELDS) | {f + "_turn" for f in FIELDS}
        roles = {t["turn"]: t["role"] for t in r["turns"]}
        for f, role in FIELDS.items():
            val = p[f]
            turn = p[f + "_turn"]
            assert val in ("yes", "no", "unclear")
            assert (
                (type(turn) is int and roles.get(turn) == role)
                if val == "yes"
                else turn is None
            )
            g = r["gold"].get(f)
            if g is None:
                continue
            correct = val == g["label"]
            cited = correct and (
                val != "yes" or g["turns"] is None or turn in g["turns"]
            )
            c = fields[f]
            c["n"] += 1
            c["joint"] += cited
            c["status"] += correct
            c["negative"] += g["label"] == "no"
            c["positive"] += g["label"] == "yes"
            c["false_yes"] += val == "yes" and g["label"] == "no"
            c["wrong_source_given_correct_yes"] += (
                val == g["label"] == "yes" and not cited
            )
            totals["eligible"] += 1
            totals["joint"] += cited
    return dict(
        combined_score=totals["joint"] / totals["eligible"],
        n_rows=len(rows),
        **totals,
        fields=fields,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--program_path", required=True, type=Path)
    a.add_argument("--results_dir", required=True, type=Path)
    a.add_argument("--num_replications", default=1, type=int)
    args = a.parse_args()
    base = Path(os.environ.get("TASK_SOURCE_DIR", Path(__file__).parent))
    rows = json.loads((base / "resources/development.json").read_text())
    stream = "".join(json.dumps({"turns": r["turns"]}) + "\n" for r in rows)
    try:
        proc = subprocess.run(
            [sys.executable, str(args.program_path.resolve())],
            input=stream,
            text=True,
            capture_output=True,
            check=True,
            timeout=45,
        )
        metrics = stats([json.loads(l) for l in proc.stdout.splitlines()], rows)
        correct = {"correct": True}
    except Exception as exc:
        metrics = {"combined_score": 0.0}
        correct = {"correct": False, "error": str(exc)[:160]}
    args.results_dir.mkdir(exist_ok=True, parents=True)
    for name, value in (("metrics", metrics), ("correct", correct)):
        (args.results_dir / (name + ".json")).write_text(json.dumps(value) + "\n")
