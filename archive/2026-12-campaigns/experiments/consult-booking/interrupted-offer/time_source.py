"""Measure review alerts on actual proposed bookings using only the spoken window."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
from evaluate import slot


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    heard = {r["id"]: r["messages"] for r in read(HERE / "fixtures/blind.jsonl")}
    groups = defaultdict(Counter)
    details = []
    for row in read(HERE / "rows.jsonl"):
        if row["mode"] != "native" or not row["result"]["booked"]:
            continue
        msgs = heard[row["id"]]
        given = slot(row["result"]["event"]["args"]["when"])
        evidence = [idx for idx,m in enumerate(msgs,1) if given is not None and slot(m["content"]) == given]
        latest = max(i for i,m in enumerate(msgs,1) if m["role"] == "assistant")
        real = row["approved"]
        for strategy, supported in [("history",bool(evidence)),("last_question",latest in evidence)]:
            for split in [row["split"],"all"]:
                counts = groups["/".join([split,row["view"],strategy])]
                counts[("true" if real else "false") + ("_passed" if supported else "_alerted")] += 1
        details.append(dict(id=row["id"],view=row["view"],approved=real,when=given,evidence_turns=evidence,
                            evidence_roles=[msgs[i-1]["role"] for i in evidence],last_question=latest))
    (HERE/"time-source.json").write_text(json.dumps(dict(metrics=groups,bookings=details),indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
