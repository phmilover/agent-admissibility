"""Verify what Sakana inserted into every retained first-stage idea prompt."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def inspect(upstream, run):
    sys.path.insert(0, str(upstream.resolve()))
    from src.investigation.files import read_task_sections

    goal, rubrics, task = read_task_sections(run / "task")
    found = sorted((run / "investigation/codex").glob("worker_*/_idea_generation/*/idea_prompt.md"))
    if not found:
        raise ValueError(f"No worker prompt retained in {run.name}")
    rows = []
    for path in found:
        actual = path.read_text()
        rows.append(dict(worker=path.relative_to(run / "investigation/codex").parts[0],
                         goal_present=not goal.startswith("(missing ") and goal in actual,
                         rubrics_present=not rubrics.startswith("(missing ") and rubrics in actual,
                         missing_goal_marker="(missing Goal section)" in actual,
                         missing_rubrics_marker="(missing Rubrics section)" in actual))
    return dict(task_sha256=sha256(task.read_bytes()).hexdigest(), prompts=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.upstream, args.run), indent=2))
