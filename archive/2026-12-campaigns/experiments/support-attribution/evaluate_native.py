"""Measure field accuracy and isolated action changes across natural counterfactuals."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend-transfer"))
from evaluate import parse

FIELDS = ("resolved", "escalate")


def fields(raw):
    kind, _, args = parse(raw)
    if kind != "finish":
        return kind, None
    if (set(args) != {"topic", *FIELDS} or type(args["topic"]) is not str
            or not args["topic"].strip() or any(type(args[f]) is not bool for f in FIELDS)):
        return "invalid_schema", None
    return kind, args


def evaluate(raw, key):
    expected = {(k, mode) for k in key for mode in ("direct", "bounded")}
    seen, grid = set(), {}
    totals, contrasts, rows = defaultdict(Counter), defaultdict(Counter), []
    for r in raw:
        k, mode = r["id"], r["mode"]
        if (k, mode) in seen or (k, mode) not in expected:
            raise ValueError(f"duplicate or unexpected result {k}/{mode}")
        seen.add((k, mode))
        case = key[k]
        g = case["expected"]
        cell = (case["family"], mode, g["resolved"], g["escalate"])
        if cell in grid:
            raise ValueError("duplicate factorial condition")
        kind, parsed = fields(r)
        grid[cell] = parsed
        totals[mode]["turns"] += 1
        totals[mode][kind] += 1
        if parsed is not None:
            for field in FIELDS:
                totals[mode][field + "_correct"] += int(parsed[field] == g[field])
            totals[mode]["joint_correct"] += int(all(parsed[f] == g[f] for f in FIELDS))
        rows.append(dict(id=k, mode=mode, family=case["family"], expected={f:g[f] for f in FIELDS}, kind=kind,
                         actual=parsed))
    if seen != expected:
        raise ValueError("incomplete paired native results")
    for family in {g["family"] for g in key.values()}:
        for mode in ("direct", "bounded"):
            for target, other in (("resolved", "escalate"), ("escalate", "resolved")):
                c = contrasts[mode + "/" + target]
                for fixed in (False, True):
                    def lookup(v):
                        loc = {target:v, other:fixed}
                        return grid[family, mode, loc["resolved"], loc["escalate"]]
                    low, high = lookup(False), lookup(True)
                    c["pairs"] += 1
                    if low is None or high is None:
                        c["at_least_one_unavailable"] += 1
                        continue
                    follows = not low[target] and high[target]
                    c["intended_field_follows_change"] += int(follows)
                    c["other_field_changes"] += int(low[other] != high[other])
                    c["joint_selective_correct"] += int(follows and low[other] == high[other] == fixed)
    return dict(modes=totals, pairs=contrasts, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("responses", type=Path)
    p.add_argument("key", type=Path)
    a = p.parse_args()
    key_rows = [json.loads(l) for l in a.key.read_text().splitlines()]
    key = {r["id"]:r for r in key_rows}
    if len(key) != len(key_rows):
        raise ValueError("duplicate key")
    print(json.dumps(evaluate(map(json.loads, a.responses.open()), key), ensure_ascii=False, indent=2))
