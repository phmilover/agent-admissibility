"""Simple seed: classify the preceding question, then distinguish a clear customer refusal or delay."""

import json, re, sys


def select(messages):
    q = next(
        m["content"].lower() for m in reversed(messages) if m["role"] == "assistant"
    )
    answer = next(
        m["content"].lower() for m in reversed(messages) if m["role"] == "user"
    )
    if re.search(r"памятк|инструкц", q):
        obj = "information"
    elif re.search(r"адрес|пункт", q):
        obj = "address"
    else:
        obj = "product"
    if obj != "product" or re.search(
        r"подума|решени|уточн|пока не|немного времени", answer
    ):
        val = "undecided"
    elif re.search(r"\bнет\b|отказыва|не нужно|не надо|не добав|не включ", answer):
        val = "declined"
    else:
        val = "accepted"
    return {"object": obj, "decision": val}


for line in sys.stdin:
    print(json.dumps(select(json.loads(line)["messages"])))
