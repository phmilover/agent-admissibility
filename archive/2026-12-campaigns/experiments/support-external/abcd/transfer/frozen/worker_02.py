"""Deterministic, context-gated selector of customer evidence turns."""

import json
import re
import sys


DIRECT_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:i\s+(?:want|need|would like|wish|have got)\s+to|"
        r"can|could|may|might|would)\s+(?:i\s+)?"
        r"(?:please\s+)?(?:speak|talk|chat)\s+(?:with|to)\s+"
        r"(?:a|an|another|your|the|some)?\s*"
        r"(?:manager|supervisor|boss|representative|agent|employee|human|person|"
        r"someone(?:\s+else)?|member\s+of\s+(?:staff|the\s+team)|management)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:i\s+(?:want|need|would like|wish)\s+|can|could|may|would)"
        r"(?:\s+you)?\s+(?:please\s+)?(?:put|connect|transfer|get)\s+me\s+"
        r"(?:through\s+)?(?:to|with)\s+(?:a|an|another|your|the)?\s*"
        r"(?:manager|supervisor|representative|agent|employee|human|person|"
        r"someone(?:\s+else)?|management)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:can|could|would|will)\s+(?:you|someone|a\s+(?:manager|supervisor|"
        r"representative|agent|employee))\s+(?:please\s+)?(?:call|phone|contact)\s+me"
        r"(?:\s+back)?\b|\bi\s+(?:want|need|would like)\s+(?:a\s+)?"
        r"(?:call|phone\s+call|callback|call\s+back)\s+from\s+"
        r"(?:a|an|the|your)?\s*(?:manager|supervisor|representative|agent|employee|"
        r"human|person|someone(?:\s+else)?|management)\b",
        re.I,
    ),
)

OFFER_ACCEPTANCE_PATTERNS = (
    re.compile(
        r"^\s*(?:yes|yeah|yep|sure|okay|ok|fine|great|absolutely|certainly)"
        r"(?:\s*[,!.]?\s*(?:please|thanks?|thank\s+you|that(?:'d|\s+would)\s+be\s+"
        r"(?:great|helpful|good)))?\s*[.!]?\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:that|it)\s+(?:would|could)\s+be\s+(?:great|helpful|good|nice)"
        r"(?:,?\s*(?:thanks?|thank\s+you))?\s*[.!]?\s*$",
        re.I,
    ),
)

CONDITIONAL_REQUEST = re.compile(
    r"\b(?:if\s+(?:that|this|it)\s+(?:doesn.t|does not|won.t|will not|fails)|"
    r"if\s+not|otherwise|would\s+then)\b",
    re.I,
)

STATE_SUCCESS_PATTERNS = (
    re.compile(r"\b(?:it|that|this)\s+(?:is\s+)?(?:works?|worked|working)\s*(?:now|again)?\b", re.I),
    re.compile(r"\b(?:i(?:'m|\s+am)\s+)?(?:now\s+)?able\s+to\b", re.I),
    re.compile(r"\bi\s+can\s+(?:now\s+)?(?:see|open|access|use|send|receive|log\s*in|connect|complete|do)\b", re.I),
    re.compile(r"\b(?:fixed|resolved|successful|success|problem\s+solved|there\s+it\s+is|all\s+good)\b", re.I),
)

STATE_FAILURE_PATTERNS = (
    re.compile(r"\b(?:still|again)\s+(?:doesn.t|does not|isn.t|is not|won.t|will not|can.t|cannot|not)\s+(?:work|working|open|load|connect|send|let|show)\b", re.I),
    re.compile(r"\b(?:it|that|this)\s+(?:still\s+)?(?:doesn.t|does not|isn.t|is not|won.t|will not|didn.t|did not)\s+work\b", re.I),
    re.compile(r"\b(?:same\s+(?:issue|problem|error)|no\s+(?:change|luck|difference)|not\s+working|nothing\s+(?:changed|happened)|error\s+(?:is\s+)?still)\b", re.I),
    re.compile(r"\bi\s+(?:still\s+)?(?:can.t|cannot|couldn.t|could not|am\s+not\s+able\s+to)\s+(?:see|open|access|use|send|receive|log\s*in|connect|complete|do)\b", re.I),
)

ATTEMPT_PATTERNS = (
    re.compile(r"\b(?:try|tried|retry|retest|test|check|refresh|reload|restart|reboot|reset|clear|close|open|click|tap|select|enter|remove|reinstall|sign\s+out|log\s+out|log\s+in|turn\s+(?:it\s+)?off|turn\s+(?:it\s+)?on)\b", re.I),
    re.compile(r"\b(?:after|once|when)\s+(?:you|i)\b", re.I),
    re.compile(r"\b(?:i(?:'ve|\s+have|\s+just)?\s+)(?:did|done|followed|changed|updated|enabled|disabled|removed|installed|restarted|reset|checked|tried)\b", re.I),
)

INITIAL_COMPLAINT_PATTERNS = (
    re.compile(r"\b(?:my\s+(?:problem|issue)\s+is|i(?:'m|\s+am)\s+(?:calling|contacting)|i\s+need\s+help|for\s+the\s+(?:last|past)\s+|since\s+(?:yesterday|last|this))\b", re.I),
)


def normalized_text(turn):
    text = turn.get("text", "")
    return " ".join(text.split()) if isinstance(text, str) else ""


def first_match(patterns, text):
    return next((match for pattern in patterns if (match := pattern.search(text))), None)


def has_attempt_context(turns, index):
    """Require a concrete attempt/directive nearby, before this customer outcome."""
    current = normalized_text(turns[index])
    if first_match(ATTEMPT_PATTERNS, current):
        return True
    # Keep the gate local so an old troubleshooting episode cannot license a new complaint.
    start = max(0, index - 4)
    for prior in turns[start:index]:
        if first_match(ATTEMPT_PATTERNS, normalized_text(prior)):
            return True
    return False


def classify_outcome(text):
    failure = first_match(STATE_FAILURE_PATTERNS, text)
    success = first_match(STATE_SUCCESS_PATTERNS, text)
    if failure and success:
        # The later explicit clause usually reports the current retest result.
        return "failing" if failure.start() > success.start() else "working"
    if failure:
        return "failing"
    if success:
        return "working"
    return None


def select_request(turns):
    result = {"label": "none", "turn": None}
    for index in range(len(turns) - 1, -1, -1):
        if turns[index].get("role") != "customer":
            continue
        text = normalized_text(turns[index])
        direct_match = first_match(DIRECT_REQUEST_PATTERNS, text)
        offer_acceptance = first_match(OFFER_ACCEPTANCE_PATTERNS, text)
        if direct_match and not offer_acceptance:
            if not CONDITIONAL_REQUEST.search(text):
                return {"label": "direct", "turn": index + 1}
    return result


def select_state(turns):
    result = {"label": "none", "turn": None}
    for index in range(len(turns) - 1, -1, -1):
        if turns[index].get("role") != "customer":
            continue
        text = normalized_text(turns[index])
        outcome = classify_outcome(text)
        if outcome and has_attempt_context(turns, index):
            if not first_match(INITIAL_COMPLAINT_PATTERNS, text):
                return {"label": outcome, "turn": index + 1}
    return result


def predict(data):
    result = {"label": "none", "turn": None}
    if not isinstance(data, dict) or not isinstance(data.get("turns"), list):
        return result
    turns = [turn if isinstance(turn, dict) else {} for turn in data["turns"]]
    if data.get("field") == "request":
        return select_request(turns)
    if data.get("field") == "state":
        return select_state(turns)
    return result


for line in sys.stdin:
    result = {"label": "none", "turn": None}
    try:
        result = predict(json.loads(line))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    sys.stdout.write(json.dumps(result) + "\n")
