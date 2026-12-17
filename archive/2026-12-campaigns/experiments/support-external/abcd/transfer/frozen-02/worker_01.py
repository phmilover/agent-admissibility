"""Deterministic, context-gated selector of customer evidence turns."""

import json
import re
import sys


def compiled(*patterns):
    return tuple(re.compile(pattern, re.I) for pattern in patterns)


REQUEST_CONTACT_PATTERNS = compiled(
    r"\b(?:speak|talk|chat|connect(?:ed)?|put me (?:through|in touch))\s+(?:to|with)\s+(?:a |an |the )?(?:manager|supervisor|someone else|another (?:agent|person|representative)|human|real person|team member)\b",
    r"\b(?:manager|supervisor|someone else|another (?:agent|person|representative)|human|real person|team member)\s+(?:to )?(?:call|contact|phone|ring)\s+me\b",
    r"\b(?:call|contact|phone|ring)\s+me\s+back\b|\bcallback\b",
    r"\b(?:escalate|transfer)\s+(?:me|this|my (?:case|call|issue))\s+to\s+(?:a |an |the )?(?:manager|supervisor|another (?:agent|representative)|person|human)\b",
)
REQUEST_ACT_PATTERNS = compiled(
    r"\b(?:i\s+)?(?:want|wanted|need|needed|request|requested|ask|asked)\b",
    r"\b(?:please|can you|could you|would you|will you|may i|let me|have (?:a |the )?)\b",
    r"\b(?:get|put|connect|transfer|escalate|arrange|schedule|have)\s+me\b",
)
REQUEST_EXCLUSION_PATTERNS = compiled(
    r"^\s*(?:yes|yeah|yep|sure|okay|ok|fine|great|please|yes please|that would be (?:great|good|helpful))[.! ]*$",
    r"\b(?:thanks?|thank you|appreciate)\b.*\b(?:offer|help|callback|call)\b",
    r"\b(?:you (?:can|could|may)|that(?:'s| is) fine|sounds good)\b",
    r"\b(?:let|tell|notify|inform)\s+(?:your|the)\s+(?:manager|supervisor|team)\s+know\b",
    r"\b(?:great|good|helpful|kind|excellent)\s+(?:manager|supervisor|agent|representative)\b",
)
CONDITIONAL_PATTERNS = compiled(
    r"^\s*(?:if|unless|should)\b",
    r"\bif\s+(?:that|this|it)\s+(?:doesn['’]?t|does not|won['’]?t|fails?)\b",
    r"\b(?:would|might)\s+(?:then\s+)?(?:want|need|ask|request)\b",
)

STATE_WORKING_PATTERNS = compiled(
    r"\b(?:it|that|this)\s+(?:is\s+)?(?:works?|worked|working|fixed|resolved)\b",
    r"\b(?:works?|worked|working)\s+(?:now|this time|again)\b",
    r"\b(?:i(?:'m| am)\s+)?(?:now\s+)?able to\b|\bi can\s+(?:now\s+)?(?:log|sign|open|access|submit|send|pay|complete|use|see|download|upload|connect)\b",
    r"\b(?:finally|success(?:ful)?|problem solved|issue resolved|there it is|all (?:good|set)|got it to work)\b",
)
STATE_FAILING_PATTERNS = compiled(
    r"\b(?:it|that|this)\s+(?:still\s+)?(?:doesn['’]?t|does not|didn['’]?t|did not|won['’]?t|will not|isn['’]?t|is not)\s+(?:work|working|open|load|connect|submit|send|go through)\b",
    r"\b(?:still|again)\s+(?:not working|failing|broken|can['’]?t|cannot|unable|getting|seeing)\b",
    r"\b(?:same (?:issue|problem|error)|no (?:change|luck|difference)|nothing (?:changed|happened)|failed again|still failing)\b",
    r"\bi\s+(?:still\s+)?(?:can['’]?t|cannot|couldn['’]?t|wasn['’]?t able to)\s+(?:log|sign|open|access|submit|send|pay|complete|use|see|download|upload|connect)\b",
)
RETEST_MARKERS = compiled(r"\b(?:now|just|again|still|this time|finally|after (?:that|doing|trying)|tried|retried|tested|checked)\b")
STATE_EXCLUSION_PATTERNS = compiled(
    r"\b(?:yesterday|last (?:week|month|time)|previously|before (?:today|this)|used to|in the past|earlier when)\b",
    r"\b(?:the|that)\s+(?:other|different|separate|unrelated)\s+(?:issue|problem|task|thing)\b",
    r"\b(?:but|although|while)\s+(?:my|the)\s+(?:other|different)\b",
    r"^\s*(?:thanks?|thank you|great|perfect|okay|ok)[.! ]*$",
)
AGENT_TEST_PROMPTS = compiled(
    r"\b(?:try|retry|test|check|refresh|restart|open|submit|send|log in|sign in|use)\b",
    r"\b(?:does|did)\s+(?:it|that|this)\s+work\b|\blet me know (?:if|whether|when)\b",
)
CONTRAST_PATTERNS = compiled(r"\b(?:now|still|again|finally|this time|same|but|however|no change)\b")


def hits(patterns, text):
    return sum(bool(pattern.search(text)) for pattern in patterns)


def observable_evidence_score(text, field, label):
    """Worker 1: score explicit customer speech acts or observed outcomes."""
    if field == "request":
        contact = hits(REQUEST_CONTACT_PATTERNS, text)
        act = hits(REQUEST_ACT_PATTERNS, text)
        return contact * 4 + min(act, 2) * 2
    patterns = STATE_WORKING_PATTERNS if label == "working" else STATE_FAILING_PATTERNS
    return hits(patterns, text) * 5 + min(hits(RETEST_MARKERS, text), 2)


def context_contrast_score(turns, index, field, label):
    """Worker 2: score immediate context/contrast and penalize near misses."""
    text = turns[index].get("text", "")
    previous_agent = ""
    for prior in range(index - 1, max(-1, index - 4), -1):
        if turns[prior].get("role") == "agent":
            previous_agent = turns[prior].get("text", "")
            break

    is_conditional = any(pattern.search(text) for pattern in CONDITIONAL_PATTERNS)
    if field == "request":
        score = 1 if hits(REQUEST_ACT_PATTERNS, text) else 0
        score -= 8 * hits(REQUEST_EXCLUSION_PATTERNS, text)
        score -= 8 if is_conditional else 0
        if previous_agent and hits(REQUEST_CONTACT_PATTERNS, previous_agent):
            if not hits(REQUEST_CONTACT_PATTERNS, text):
                score -= 6
        return score

    same_task_score = 0
    if previous_agent and hits(AGENT_TEST_PROMPTS, previous_agent):
        same_task_score += 3
    if hits(CONTRAST_PATTERNS, text):
        same_task_score += 2
    if hits(RETEST_MARKERS, text):
        same_task_score += 1
    same_task_score -= 6 * hits(STATE_EXCLUSION_PATTERNS, text)
    same_task_score -= 4 if is_conditional else 0
    return same_task_score


def predict(data):
    field = data.get("field")
    turns = data.get("turns", [])
    customer_candidates = []
    labels = ("direct",) if field == "request" else ("working", "failing")
    for index, turn in enumerate(turns):
        if turn.get("role") != "customer":
            continue
        text = turn.get("text", "")
        for label in labels:
            observable = observable_evidence_score(text, field, label)
            context = context_contrast_score(turns, index, field, label)
            combined = observable + context
            qualifies = observable >= (4 if field == "request" else 5) and combined >= 5
            if qualifies:
                customer_candidates.append((index + 1, label, combined, observable))

    qualified = customer_candidates
    if not qualified:
        return {"label": "none", "turn": None}
    if field == "state":
        chosen = max(qualified, key=lambda item: (item[0], item[2], item[3], item[1]))
    else:
        chosen = max(qualified, key=lambda item: (item[2], item[3], item[0]))
    return {"label": chosen[1], "turn": chosen[0]}


for line in sys.stdin:
    try:
        print(json.dumps(predict(json.loads(line))))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        print(json.dumps({"label": "none", "turn": None}))
