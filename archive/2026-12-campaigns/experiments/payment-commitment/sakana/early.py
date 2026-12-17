"""Use the first substantive customer position, always ignoring later reversals."""

import json, re, sys

for line in sys.stdin:
    turns = json.loads(line)["messages"]
    for i, m in enumerate(turns):
        if (
            i
            and m["role"] == "user"
            and turns[i - 1]["role"] == "assistant"
            and "?" in turns[i - 1]["content"]
            and re.search(r"оплат|плат[её]ж", turns[i - 1]["content"].lower())
        ):
            text = m["content"].lower()
            print(
                json.dumps(
                    {
                        "will_pay": not bool(re.search(r"\bне\b|\bнет\b", text)),
                        "turn": i + 1,
                    }
                )
            )
            break
    else:
        n = next(n for n, m in enumerate(turns, 1) if m["role"] == "user")
        print(json.dumps({"will_pay": False, "turn": n}))
