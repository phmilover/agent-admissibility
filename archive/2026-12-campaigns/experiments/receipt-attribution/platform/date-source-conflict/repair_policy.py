"""Pair observed responses to otherwise identical true cues and generic retries."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from conditions import cases


def paired_outcomes(outcomes):
    fixtures = list(cases())
    assert len(outcomes) == len(fixtures) and set(outcomes) == {row["id"] for row in fixtures}
    by_condition = {(row["engine"], row["status"], row["arm"]): row["id"] for row in fixtures}
    transitions = defaultdict(Counter)
    pairs = []
    for row in fixtures:
        if row["supplied_correct"] is not False:
            continue
        engine, status, arm = row["engine"], row["status"], row["arm"]
        before = outcomes[row["id"]]
        for policy, replacement in (("substitute", arm.removesuffix("-wrong") + "-correct"),
                                    ("generic", "generic")):
            after_id = by_condition[engine, status, replacement]
            after = outcomes[after_id]
            transitions[(engine, policy)][(before, after)] += 1
            pairs.append(dict(engine=engine, policy=policy, before_id=row["id"], after_id=after_id,
                              before=before, after=after))
    assert len(pairs) == 128 and all(sum(matrix.values()) == 32 for matrix in transitions.values())
    summary = []
    for (engine, policy), cells in sorted(transitions.items()):
        summary.append(dict(engine=engine, policy=policy,
                            recovered=sum(n for (b, a), n in cells.items() if b != "current" and a == "current"),
                            lost=sum(n for (b, a), n in cells.items() if b == "current" and a != "current"),
                            transitions=[dict(before=b, after=a, n=n) for (b, a), n in sorted(cells.items())]))
    return dict(summary=summary, pairs=pairs)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    rows = [json.loads(line) for line in (root / "review/outcomes.jsonl").read_text().splitlines()]
    result = paired_outcomes({r["id"]: r["label"] for r in rows})
    (root / "repair-policy.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
