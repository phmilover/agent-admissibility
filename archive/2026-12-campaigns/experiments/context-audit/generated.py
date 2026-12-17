"""Rescore free-generated values using the same fixed surface forms as the text control."""
import json
from pathlib import Path
import unicodedata
from collections import Counter

from match import aliases

root = Path(__file__).resolve().parents[1] / "context-grounding"


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def classify(case, generated):
    if generated is None:
        return "unparsed"
    matches = [label for label in ["stale", "current"]
               if clean(generated) in {clean(a) for a in aliases(case[label])}]
    if len(matches) == 1:
        return matches[0]
    return "ambiguous" if matches else "other"


if __name__ == "__main__":
    counts = {}
    meta = json.loads((root / "observations.meta.json").read_text())
    assert meta["dtype"] == "bfloat16", "expected validated rerun"
    for case, row in zip(*[map(json.loads, (root / f).read_text().splitlines())
                          for f in ["cases.jsonl", "observations.jsonl"]], strict=True):
        assert (case["split"], case["id"]) == (row["split"], row["id"])
        table = counts.setdefault(case["split"], Counter())
        table[(row["generation_outcome"], classify(case, row["generated"]))] += 1
    print(json.dumps({split:[dict(exact=exact, normalized=norm, count=n)
                             for (exact, norm),n in sorted(table.items())]
                      for split, table in counts.items()}, indent=2))
