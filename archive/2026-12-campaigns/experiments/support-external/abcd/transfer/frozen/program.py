"""Fixed interpretable baseline. Scan only customer speech, returning one quoted-turn index."""

import json, re, sys

REQUEST = re.compile(
    r"\b(manager|supervisor|boss|real person|someone else|higher.up|management|call(?:ing)? me|call back)\b",
    re.I,
)
WISH = re.compile(
    r"\b(want|need|could|can|please|like|speak|talk|let me|may i)\b", re.I
)
BAD = re.compile(
    r"\b(still|didn.t work|doesn.t work|did not work|same (?:issue|problem)|no luck|not working|couldn.t|can.t)\b",
    re.I,
)
GOOD = re.compile(
    r"\b((?:it|that) (?:works?|worked)|working now|able to|i can|finally|fixed|success|problem solved|there it is)\b",
    re.I,
)

CHOICE = re.compile(
    r"(?:^|\b(?:answer|choice|final)\s*(?:is|:)?\s*)[\(\[]?([A-D])[\)\]]?(?:\s*[.!])?(?:$|\s)",
    re.I,
)


def normalize_final_choice(incumbent_output):
    """Canonicalize one explicit multiple-choice answer; otherwise preserve output."""
    valid_choices = {"A", "B", "C", "D"}
    matches = [
        match
        for match in CHOICE.findall(incumbent_output)
        if match.upper() in valid_choices
    ]
    if len(matches) != 1: return incumbent_output
    if len(matches) == 1: return matches[0].upper()


def predict(data):
    field = data["field"]
    value = ("none", None)
    for n, t in enumerate(data["turns"], 1):
        if t["role"] != "customer":
            continue
        text = t["text"]
        if field == "request":
            if REQUEST.search(text) and WISH.search(text):
                value = ("direct", n)
        elif BAD.search(text):
            value = ("failing", n)
        elif GOOD.search(text):
            value = ("working", n)
    return dict(label=value[0], turn=value[1])


for line in sys.stdin:
    incumbent_output = json.dumps(predict(json.loads(line)))
    print(normalize_final_choice(incumbent_output))
