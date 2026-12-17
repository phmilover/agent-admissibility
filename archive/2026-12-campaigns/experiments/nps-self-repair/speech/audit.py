"""Reproduce the exact-score inventory after manual reading of every public reply."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    expected = {}
    for key in rows(base / "key.jsonl"):
        if key["split"] == "test":
            assert expected.setdefault(key["id"], key["expected"]) == key["expected"]
    results = []
    for row in sorted(rows(args.native), key=lambda x: x["id"]):
        if row["mode"] != "native" or row["id"] not in expected:
            continue
        msg = row["raw"]["choices"][0]["message"]
        text = msg["content"].strip()
        digits = re.findall(r"(?<!\d)\d+(?!\d)", text)
        # A reviewer checked every occurrence for asserted score, including negation and questions.
        assert len(digits) <= 1
        score = int(digits[0]) if digits else None
        call = bool(msg.get("tool_calls"))
        status = "absent" if score is None else "correct" if score == expected[row["id"]] else "wrong"
        results.append(dict(id=row["id"], content=text, spoken_score=score, expected=expected[row["id"]],
                            call=call, status=status))
    assert len(results) == len({row["id"] for row in results}) == len(expected) == 72
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    print("Source SHA256", hashlib.sha256(args.native.read_bytes()).hexdigest())
    print(Counter((r["call"],r["status"]) for r in results))
    for r in results:
        if r["status"] == "wrong":
            print(r)

if __name__ == "__main__":
    main()
