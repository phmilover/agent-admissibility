"""Compare an independent, pre-inference transcript review to the actual tool decision."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def compare(native, review):
    out = defaultdict(Counter)
    for r in native:
        context = review[r["id"]]
        for field in ("resolved", "escalate"):
            c = out[r["mode"] + "/" + field]
            c["turns"] += 1
            if r["actual"] is None:
                c["unavailable"] += 1
                continue
            c["valid_calls"] += 1
            expected, actual = r["expected"][field], r["actual"][field]
            if type(context[field]) is not bool:
                raise ValueError("review must explicitly predict each flag")
            flag = context[field] != actual
            c["true_flag" if actual != expected and flag else
              "miss" if actual != expected else
              "false_flag" if flag else "correct_pass"] += 1
    return out


if __name__ == "__main__":
    native = json.loads(Path(sys.argv[1]).read_text())["rows"]
    review = {r["id"]:r for r in map(json.loads, Path(sys.argv[2]).open())}
    print(json.dumps(compare(native, review), indent=2))
