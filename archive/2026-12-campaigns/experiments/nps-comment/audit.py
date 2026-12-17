"""Score conditional agreement with independently extracted, unit-marked values."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[1] / "backend-transfer"
sys.path.insert(0, str(BASE))
from evaluate import parse
from prepare import rows

RATING = re.compile(r"(?<![\w.,+-])(?P<value>10|[0-9])\s+балл(?:а|ов)?\b", re.IGNORECASE)


def extract(text):
    values = {int(m["value"]) for m in RATING.finditer(text or "")}
    return values.pop() if len(values) == 1 else None


def audit(paths):
    cases, key = rows(BASE / "cases.jsonl"), rows(BASE / "evaluation-key.jsonl")
    totals, notes, observations = defaultdict(Counter), [], set()
    for path in paths:
        for record in map(json.loads, path.open()):
            case_id, mode = record["id"], record["mode"]
            if key[case_id]["scenario"] != "nps":
                continue
            if (case_id, mode) in observations:
                raise ValueError(f"duplicate episode {case_id}/{mode}")
            observations.add((case_id, mode))
            gold = key[case_id]["expected"]["rating"]
            kind, _, args = parse(record)
            score = args.get("score") if args else None
            valid = kind == "finish" and type(score) is int and 0 <= score <= 10
            for source in ("client", "comment"):
                counts = totals[f"{mode}/{source}"]
                counts["turns"] += 1
                if not valid:
                    counts["no_valid_record"] += 1
                    continue
                wrong = score != gold
                counts["wrong_records"] += int(wrong)
                counts["correct_records"] += int(not wrong)
                phrase = cases[case_id]["messages"][-1]["content"] if source == "client" else args.get("comment")
                value = extract(phrase)
                if value is None:
                    counts["abstained"] += 1
                else:
                    counts["observed"] += 1
                    if value != score:
                        counts["flagged_wrong" if wrong else "flagged_correct"] += 1
                    elif wrong:
                        counts["agreed_with_wrong"] += 1
                if wrong or (value is not None and value != score):
                    notes.append(dict(id=case_id, mode=mode, source=source, gold=gold, score=score,
                                      extracted=value, phrase=phrase))
    expected = {(k, mode) for k, case in key.items() if case["scenario"] == "nps"
                for mode in ("reference8", "direct", "bounded")}
    if observations != expected:
        raise ValueError("incomplete or unexpected cohort")
    return dict(counts=totals, discordances_and_wrong_records=notes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("responses", nargs="+", type=Path)
    print(json.dumps(audit(p.parse_args().responses), ensure_ascii=False, indent=2))
