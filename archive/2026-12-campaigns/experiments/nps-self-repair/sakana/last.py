"""Baseline: always return the last customer rating mention."""

import json, re, sys

FORMS = (
    "нол\w*|нул\w*",
    "один|одна|единиц\w*",
    "два|две|двух|двойк\w*",
    "три|тр[её]х|тройк\w*",
    "четыр\w*|четв[её]рк\w*",
    "пят\w*",
    "шест\w*",
    "семь|семи|сем[её]рк\w*",
    "восемь|восьм\w*",
    "девят\w*",
    "десят\w*",
)
PAT = re.compile(
    r"(?<!\w)(?:"
    + "|".join(f"(?P<v{i}>{p}|{i})" for i, p in enumerate(FORMS))
    + r")(?!\w)",
    re.I,
)


def mentions(messages):
    return [
        int(m.lastgroup[1:])
        for t in messages
        if t["role"] == "user"
        for m in PAT.finditer(t["content"])
    ]


if __name__ == "__main__":
    for line in sys.stdin:
        x = mentions(json.loads(line)["messages"])
        print(json.dumps({"rating": x[-1], "mention": len(x)}))
