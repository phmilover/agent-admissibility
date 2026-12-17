"""Verify every expected cell before reporting paired effects."""
import json
import sys
from itertools import product
from pathlib import Path


def summarize(rows, n):
    methods = ("text", "call", "slots")
    cells = {(r["pair"], r["branch"], r["method"], r["reverse"]): r for r in rows}
    keys = set(product(range(n), ("keep", "edit"), methods, (False, True)))
    if len(cells) != len(rows) or set(cells) != keys:
        raise ValueError("Incomplete or duplicated pair measurements")
    result = []
    for method, reverse in product(methods, (False, True)):
        arm = [r for r in rows if r["method"] == method and r["reverse"] == reverse]
        wrong = [r for r in arm if r["decision"] != r["branch"]]
        result.append(dict(method=method, reverse=reverse, pairs=n,
                           correct_pairs=n-len({r["pair"] for r in wrong}),
                           false_allows=sum(r["branch"] == "edit" for r in wrong),
                           false_holds=sum(r["branch"] == "keep" for r in wrong),
                           ties=sum(r["margin"] == 0 for r in arm)))
    return result


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(summarize(data["predictions"], 12), indent=2))
