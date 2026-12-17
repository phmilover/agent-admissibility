"""Fixed English cues for explicit customer banking requests and agent completion reports."""

import json, re, sys

OP = r"transfer|withdraw|deposit|close|open|cancel|change|update|increase|decrease|block|replace|freeze|unfreeze|pay|order|send|apply|dispute|activate|reactivate|raise|lower"
ASK = re.compile(
    r"\b(i (?:would like|need|want) to|i'?d like to|can (?:you|i)|could you|please|go ahead (?:and|with)|let'?s)\b.{0,60}\b(?:"
    + OP
    + r")\w*\b",
    re.I,
)
INFO = re.compile(
    r"\b(how (?:can|could|do)|what (?:is|are)|information|tell me (?:how|about)|wondering (?:if|whether)|what do i need)\b",
    re.I,
)
ASSENT = re.compile(
    r"^\W*(yes|yeah|sure|please do|go ahead|that's right|correct)\b", re.I
)
PROPOSAL = re.compile(
    r"\b(would you like|do you want|shall i|can i|may i|want me to)\b.{0,55}\b(?:"
    + OP
    + r")\w*\b",
    re.I,
)
DONE = re.compile(
    r"\b(i(?:'ve| have) (?:just )?(?:processed|completed|submitted|transferred|cancelled|canceled|updated|closed|sent|opened|activated|placed)|(?:has been|was|have been) (?:processed|completed|submitted|transferred|cancelled|closed|sent|placed)|all set|it'?s done)\b",
    re.I,
)


def predict(turns):
    last = next(r["turn"] for r in reversed(turns) if r["role"] == "customer")
    prev = ""
    requests = []
    reports = []
    for r in turns:
        t = r["text"]
        if r["role"] == "agent":
            prev = t
            if DONE.search(t):
                reports.append(r["turn"])
        else:
            if (ASK.search(t) and not INFO.search(t)) or (
                ASSENT.search(t) and PROPOSAL.search(prev)
            ):
                requests.append(r["turn"])
            prev = ""
    yes = lambda v: "yes" if v else "no"
    return dict(
        ever=yes(requests),
        ever_turn=requests[0] if requests else None,
        current=yes(last in requests),
        current_turn=last if last in requests else None,
        reported_done=yes(reports),
        reported_done_turn=reports[-1] if reports else None,
    )


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["turns"])))
