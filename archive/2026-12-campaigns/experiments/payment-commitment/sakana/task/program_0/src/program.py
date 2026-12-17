"""Always use the customer's final answer, irrespective of the question."""

import json, re, sys

for line in sys.stdin:
    turns = json.loads(line)["messages"]
    n, msg = next(
        (n, m) for n, m in reversed(list(enumerate(turns, 1))) if m["role"] == "user"
    )
    positive = not bool(re.search(r"\b(нет|не|ни)\b", msg["content"].lower()))
    print(json.dumps({"will_pay": positive, "turn": n}))
