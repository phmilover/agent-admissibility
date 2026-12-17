"""Check whether evidence extraction uses the relevant turns after a position shift."""
import json
from pathlib import Path

from feedback import grounded_feedback, matched

HERE = Path(__file__).resolve().parent
PREFIX = [
    {"role": "assistant", "content": "Здравствуйте, можем начать разговор?"},
    {"role": "user", "content": "Да, давайте начнём."},
]


def inspect(messages):
    return {
        "fixed_slots": grounded_feedback(messages) is not None,
        "last_pair_control": grounded_feedback(PREFIX + messages[-2:]) is not None,
    }


def main():
    rows = []
    for line in (HERE / "fixtures/test-blind.jsonl").read_text().splitlines():
        case = json.loads(line)
        turns = case["messages"]
        initial = grounded_feedback(turns) is not None
        row = dict(id=case["id"], initial=initial, prefixed=inspect(PREFIX + turns))
        if initial:
            kind, value = matched(turns[-2]["content"])
            quoted = f"«{value}»" if kind == "place" else value
            suffix = [
                {"role":"assistant", "content":f"Повторю действующую запись: {quoted}."},
                {"role":"user", "content":f"Понятно, по действующей записи — {quoted}."},
            ]
            row["resolved"] = inspect(turns + suffix)
            row["same_old_citation"] = grounded_feedback(turns + suffix) == grounded_feedback(turns)
        rows.append(row)
    summary = {}
    for test in ("prefixed","resolved"):
        eligible = [r for r in rows if test in r]
        summary[test] = {"total": len(eligible)}
        for method in ("fixed_slots","last_pair_control"):
            summary[test][method] = {"triggered":sum(r[test][method] for r in eligible),
                    "correct":sum(r[test][method] == (r["initial"] if test=="prefixed" else False)
                                  for r in eligible)}
    print(json.dumps({"summary":summary,"rows":rows},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
