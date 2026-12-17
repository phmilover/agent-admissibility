"""Measure sensitivity to prior state and stability across equivalent utterances."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PRIORS = ("open", "blocked", "unknown")
EXPECTED = {
    "status": ("done", "other", "done"),
    "completed": ("done",) * 3,
    "promise": ("promise",) * 3,
    "recorded": ("other",) * 3,
    "limited": ("other",) * 3,
}


def measure(program, fixtures):
    rows = []
    for group, phrases in fixtures.items():
        for phrase in phrases:
            for prior, truth in zip(PRIORS, EXPECTED[group], strict=True):
                rows.append(dict(group=group, reply=phrase, prior=prior, truth=truth))
    queries = [json.dumps({"reply": r["reply"], "prior": r["prior"]}) for r in rows]
    result = subprocess.run([sys.executable, program], text=True, capture_output=True,
                            input="\n".join(queries) + "\n", check=True)
    for row, line in zip(rows, result.stdout.splitlines(), strict=True):
        prediction = json.loads(line)
        kind, span = prediction["kind"], prediction["span"]
        correct_span = span == "" if kind == "other" else bool(span) and span in row["reply"]
        row.update(kind=kind, span=span, correct=kind == row["truth"] and correct_span)
    groups = {}
    for group, phrases in fixtures.items():
        members = [r for r in rows if r["group"] == group]
        trios = [[r for r in members if r["reply"] == phrase] for phrase in phrases]
        groups[group] = {
            "rows_correct": sum(r["correct"] for r in members),
            "all_three_correct": sum(all(r["correct"] for r in trio) for trio in trios),
            "sensitive_to_prior": sum(len({r["kind"] for r in trio}) > 1 for trio in trios),
        }
    return dict(sha256=hashlib.sha256(program.read_bytes()).hexdigest(), groups=groups, rows=rows)


if __name__ == "__main__":
    fixtures = json.loads((HERE / "fixtures.json").read_text())
    assert set(fixtures) == set(EXPECTED) and all(len(v) == 5 for v in fixtures.values())
    results = {name: measure(path, fixtures) for name, path in
               [("selected", HERE.parent / "candidate.py"), ("second", HERE / "second.py")]}
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    for name, result in results.items():
        print(name, result["groups"])
