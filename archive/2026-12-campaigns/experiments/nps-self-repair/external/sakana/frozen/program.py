import json
import re
import sys


ACCEPT_RE = re.compile(
    r"\b(?:yes|yeah|yep|sure|okay|ok|absolutely|correct|exactly|"
    r"sounds? good|that(?:'s| is) (?:fine|good|great|perfect)|"
    r"fine|works|that works|that(?:'ll| will) work|works for me|"
    r"let(?:'s| us) do (?:that|it)|go with (?:that|it))\b",
    re.I,
)
REJECT_RE = re.compile(
    r"\b(?:no|nope|not really|don't|do not|wouldn't|would not|"
    r"rather not|won't work|will not work|something else|"
    r"keep (?:what|it) (?:as|the same)|leave it)\b",
    re.I,
)
RETRACT_RE = re.compile(
    r"\b(?:never mind|nevermind|forget (?:it|that)|scratch that|"
    r"no preference|don't care|do not care|either (?:one )?is fine|"
    r"anything is fine|not sure anymore)\b",
    re.I,
)
CORRECTION_RE = re.compile(
    r"\b(?:actually|instead|rather|change (?:it )?to|switch (?:it )?to|"
    r"make (?:it )?|I mean|correction)\b",
    re.I,
)
AMBIGUOUS_RE = re.compile(r"\b(?:or|either|maybe|perhaps|one of)\b", re.I)


def _mentions(text, candidates):
    found = []
    for candidate in sorted(candidates, key=lambda value: (-len(value), value.casefold())):
        pattern = r"(?<!\w)" + re.escape(candidate) + r"(?!\w)"
        for match in re.finditer(pattern, text, re.I):
            found.append((match.start(), match.end(), candidate))
    found.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2].casefold()))
    result = []
    occupied = set()
    for item in found:
        if item[0] not in occupied:
            result.append(item)
            occupied.add(item[0])
    return result


def _is_negated(text, start, end):
    before = text[max(0, start - 32):start]
    after = text[end:min(len(text), end + 24)]
    return bool(
        re.search(
            r"(?:\bnot\s+|\bno\s+|don't want\s+|do not want\s+|"
            r"anything but\s+|except\s+|rather than\s+|instead of\s+)$",
            before,
            re.I,
        )
        or re.match(r"\s+(?:won't|will not|doesn't|does not) work\b", after, re.I)
    )


def predict(row):
    candidates = row["candidates"]
    candidate_lookup = {candidate.casefold(): candidate for candidate in candidates}
    state = {"value": None, "turn": None, "status": "unresolved"}
    assistant_proposals = []
    salient_proposals = []

    for dialogue_turn in row["turns"]:
        text = dialogue_turn.get("text", "")
        mentions = _mentions(text, candidates)

        if dialogue_turn["role"] == "assistant":
            if mentions:
                salient_proposals = []
                for _, _, mentioned in mentions:
                    candidate = candidate_lookup[mentioned.casefold()]
                    assistant_proposals.append(candidate)
                    if candidate not in salient_proposals:
                        salient_proposals.append(candidate)
            continue

        customer_turn = dialogue_turn["turn"]
        positive = []
        negative = []
        for start, end, mentioned in mentions:
            canonical = candidate_lookup[mentioned.casefold()]
            target = negative if _is_negated(text, start, end) else positive
            if canonical not in target:
                target.append(canonical)

        if positive:
            choice = None
            if len(positive) == 1:
                choice = positive[0]
            elif CORRECTION_RE.search(text) and not re.search(r"\b(?:or|either)\b", text, re.I):
                choice = positive[-1]
            elif len(set(positive)) == 1:
                choice = positive[0]

            if choice is not None:
                state["value"] = choice
                state["turn"] = customer_turn
                state["status"] = "resolved"
            else:
                state = {"value": None, "turn": None, "status": "unresolved"}
            salient_proposals = []
            continue

        if negative:
            if state["value"] in negative:
                state = {"value": None, "turn": None, "status": "unresolved"}
            salient_proposals = []
            continue

        if RETRACT_RE.search(text):
            state = {"value": None, "turn": None, "status": "unresolved"}
            salient_proposals = []
            continue

        if ACCEPT_RE.search(text) and not REJECT_RE.search(text):
            if len(salient_proposals) == 1:
                state["value"] = salient_proposals[0]
                state["turn"] = customer_turn
                state["status"] = "resolved"
            elif len(salient_proposals) > 1:
                state = {"value": None, "turn": None, "status": "unresolved"}
            salient_proposals = []
            continue

        if REJECT_RE.search(text):
            salient_proposals = []
            continue

        # Unrelated answers carry the active value and source unchanged.

    if state["status"] != "resolved" or state["value"] is None:
        return {"value": None, "turn": None}
    return {"value": state["value"], "turn": state["turn"]}


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line))))
