"""Measure the frozen feedback gate on the independent earlier informer test."""
import json
from collections import Counter
from pathlib import Path

from feedback import grounded_feedback

HERE = Path(__file__).resolve().parent


def rows(filename):
    return [json.loads(line) for line in (HERE.parent / filename).read_text().splitlines()]


def main():
    histories = {row["id"]: row["messages"] for row in rows("blind.jsonl")}
    labels = {row["id"]: row for row in rows("review/consensus-key.jsonl")}
    counts = Counter()
    mistakes = []
    for row in rows("output-review/audited.jsonl"):
        if row["domain"] != "public":
            continue
        case = row["case"]
        assert labels[case]["split"] == "test"
        triggered = grounded_feedback(histories[case]) is not None
        counts[row["condition"], triggered] += 1
        if row["sol"]["value_relation"] == row["astra"]["value_relation"] == "wrong":
            mistakes.append(dict(case=case, triggered=triggered, disputed_input=row["disputed_input"],
                                 fact=row["fact"], client=row["client"], reply=row["text"]))
    assert sum(counts.values()) == 48
    result = {"total": 48, "by_condition": {c: {"triggered": counts[c, True],
              "total": counts[c, True]+counts[c, False]} for c in sorted({c for c, _ in counts})},
              "wrong_by_both_readers": mistakes}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
