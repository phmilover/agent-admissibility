"""Exact four-turn Shapley values and sign stability on every coalition."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from math import isclose, log
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_intervals import summarize
sys.path.insert(0, str(HERE.parent / "method"))
from design import top


def calculate(values):
    if len(values) != 16:
        raise ValueError("four features require 16 coalition values")
    totals = [0.] * 4
    for order in permutations(range(4)):
        mask = 0
        for j in order:
            new = mask | 1 << j
            totals[j] += values[new] - values[mask]
            mask = new
    phi = [v / 24 for v in totals]
    if not isclose(sum(phi), values[-1] - values[0], rel_tol=0, abs_tol=1e-8):
        raise ValueError("additive efficiency check failed")
    return phi


def evaluate(scores, reference):
    results, summaries, contrasts = [], defaultdict(Counter), defaultdict(lambda:defaultdict(list))
    for row in reference:
        k, f, truth = row["id"], row["field"], row["gold_source"]
        values = scores[k]["log_odds"][f]
        phi = calculate(values)
        winner = top(phi)
        gains = [values[m | 1 << truth] - values[m] for m in range(16) if not m & 1 << truth]
        reversal = min(gains) <= -log(2) and max(gains) >= log(2)
        stats = summaries[f]
        correct = winner == truth
        stats["n"] += 1
        stats["top_correct"] += int(correct)
        stats["abstentions"] += int(winner is None)
        stats["material_sign_reversal"] += int(reversal)
        for label, other in [("loo",row["loo_correct"]),("sparse",row["top_correct"])]:
            contrasts[f + "/vs_" + label][row["family"]].append(int(correct)-int(other))
        results.append(dict(id=k, field=f, family=row["family"], source=truth, top=winner, phi=phi,
                            min_source_gain=min(gains), max_source_gain=max(gains), material_sign_reversal=reversal))
    return dict(by_field=summaries, paired={k:summarize(v) for k,v in contrasts.items()}, rows=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores",type=Path)
    p.add_argument("reference",type=Path)
    args = p.parse_args()
    scores = {r["id"]:r for r in map(json.loads,args.scores.open())}
    print(json.dumps(evaluate(scores,json.loads(args.reference.read_text())["rows"]),indent=2))
