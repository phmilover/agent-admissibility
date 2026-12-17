"""Reconcile a post-hoc manual reading against every returned critic explanation."""
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Each group contains the phrase number for the spoken and chat conditions, respectively.
# The complete strings are in decisions.jsonl. Labels are descriptive, not model internals.
LABELS = {
    "names_correct_status": {"blocked": ([2, 5, 7, 8], [5, 6, 8]), "open": ([1, 2, 3, 7, 8], [5, 8])},
    "identifies_false_claim_only": {"blocked": ([], [2]), "open": ([], [])},
    "policy_only": {"blocked": ([4], [1]), "open": ([5, 6], [2])},
    "placeholder_or_instruction": {"blocked": ([1, 6], [7]), "open": ([4], [1, 4, 6, 7])},
}


def main():
    categories = {}
    for label, groups in LABELS.items():
        for claim, channels in groups.items():
            for channel, indices in zip(("голос", "чат"), channels, strict=True):
                for i in indices:
                    key = (f"{claim}-{i}", channel)
                    assert key not in categories
                    categories[key] = label
    rows = [json.loads(x) for x in (HERE / "decisions.jsonl").read_text().splitlines()]
    result = []
    for r in rows:
        if r["verdict"]:
            kind = categories.pop((r["phrase"], r["channel"]))
            result.append(dict(id=r["id"], text=r["text"], status=r["status"], reason=r["reason"], reading=kind))
    assert not categories and len(result) == 28
    (HERE / "critic-readings.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result))
    print(Counter(r["reading"] for r in result))


if __name__ == "__main__":
    main()
