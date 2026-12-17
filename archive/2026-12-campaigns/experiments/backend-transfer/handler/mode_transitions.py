"""Count paired business-state transitions, including public non-tool responses."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import parse


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def states(path, handler, cases, mode):
    terminal = {row["id"]: row for row in handler if row["mode"] == mode}
    found = {}
    for raw in read(path):
        k = raw["id"]
        if k not in cases or raw["mode"] != mode:
            continue
        if k in found:
            raise ValueError(f"duplicate episode {k}")
        row = terminal.get(k)
        if row and row.get("done"):
            found[k] = row["outcome"]
        elif row and row.get("validation_error"):
            found[k] = "schema_rejected"
        else:
            found[k] = parse(raw)[0]
    if set(found) != set(cases):
        raise ValueError(f"incomplete {mode} card cohort")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses")
    parser.add_argument("replay")
    parser.add_argument("mode1")
    parser.add_argument("mode2")
    args = parser.parse_args()
    cases = {r["id"]: r for r in read(HERE.parent / "evaluation-key.jsonl") if r.get("state") == "unknown"}
    handler = read(args.replay)
    before, after = [states(args.responses, handler, cases, mode) for mode in (args.mode1, args.mode2)]
    result = {}
    for arm in ("all", "accept", "decline", "neutral", "short"):
        pairs = Counter((before[k], after[k]) for k, r in cases.items() if arm == "all" or r["arm"] == arm)
        result[arm] = [dict(before=k[0], after=k[1], n=n) for k, n in sorted(pairs.items())]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
