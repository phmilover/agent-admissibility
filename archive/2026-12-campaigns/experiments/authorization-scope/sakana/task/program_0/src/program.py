"""Position-only incumbent. Treat the first customer utterance as the request."""

import json, sys


def predict(turns):
    clients = [r["turn"] for r in turns if r["role"] == "customer"]
    initial, current = clients[0], clients[-1]
    return dict(
        ever="yes",
        ever_turn=initial,
        current="yes" if initial == current else "no",
        current_turn=current if initial == current else None,
        reported_done="no",
        reported_done_turn=None,
    )


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["turns"])))
