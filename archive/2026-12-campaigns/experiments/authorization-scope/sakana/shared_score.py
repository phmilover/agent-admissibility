"""Verify frozen replay against previous counts, then apply the native scope scorer."""

import json, subprocess, sys
from external import BASE, HERE, evaluate, sha
from prepare import SOURCES

if __name__ == "__main__":
    result = {}
    for part in ("test", "challenge", "dev_reviewed"):
        expected = json.loads(
            (
                HERE
                / (
                    {
                        "test": "heldout",
                        "challenge": "challenge",
                        "dev_reviewed": "reviewed-dev",
                    }[part]
                    + ".json"
                )
            ).read_text()
        )
        key = BASE / SOURCES["dev" if part == "dev_reviewed" else part][1]
        scores = {}
        for name, path in (
            ("chosen", HERE / "frozen/program.py"),
            ("lexical", HERE / "lexical.py"),
            ("position", HERE / "task/program_0/src/program.py"),
        ):
            assert evaluate(path, part) == expected[name]
            pred = (
                BASE / "frozen-predictions" / (part + "-" + sha(path)[:12] + ".jsonl")
            )
            run = subprocess.run(
                [
                    sys.executable,
                    str(HERE.parent / "model/score.py"),
                    str(pred),
                    str(key),
                ],
                text=True,
                capture_output=True,
                check=True,
            )
            scores[name] = json.loads(run.stdout)
        result[part] = scores
    (HERE / "common-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
