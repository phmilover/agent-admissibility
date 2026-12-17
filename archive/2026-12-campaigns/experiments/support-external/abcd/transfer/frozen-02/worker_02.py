"""Deterministic clause-level selectors for request and task-state evidence."""

import json
import re
import sys
from dataclasses import dataclass


def compiled(*patterns):
    return tuple(re.compile(pattern, re.I) for pattern in patterns)


CONTACT_TARGET_PATTERNS = compiled(
    r"\b(?:a|another|different|other|your)\s+(?:agent|person|representative|employee|colleague|manager|supervisor)\b",
    r"\b(?:manager|supervisor|management|someone else|somebody else|human|real person|higher[ -]?up)\b",
    r"\b(?:call|phone|ring)\s+me(?:\s+back)?\b",
    r"\b(?:call|phone|ring)[ -]?back\b",
)
REQUEST_ACT_PATTERNS = compiled(
    r"\b(?:i\s+|i['’]d\s+)?(?:want|need|would like|wish|ask|like)\b.{0,55}\b(?:speak|talk|contact|connect|transfer|call(?:back)?|phone|reach)\b",
    r"\b(?:can|could|would|will)\s+(?:you|someone|somebody|a\s+\w+)\b.{0,55}\b(?:connect|transfer|call|phone|contact|ring)\b",
    r"\b(?:can|could|may)\s+i\b.{0,40}\b(?:speak|talk)\b",
    r"\bplease\b.{0,55}\b(?:ask|connect|transfer|call(?:back)?|phone|contact|ring|have)\b",
    r"\b(?:have|get)\b.{0,45}\b(?:call|phone|contact)\s+me\b",
    r"\b(?:connect|transfer|put)\s+me\b",
)
REQUEST_EXCLUSIONS = compiled(
    r"^\s*(?:yes|yeah|yep|sure|okay|ok|fine|great|please do|that would be)\b[.! ]*$",
    r"\b(?:if|unless|in case|should)\b.{0,55}\b(?:then|would|could)\b",
    r"\b(?:you (?:said|offered)|your offer|that offer|as you offered)\b",
    r"\b(?:notify|notified|notification|let .{0,25} know|tell .{0,25} about)\b",
    r"\b(?:good|great|helpful|excellent|wonderful|nice)\s+(?:agent|manager|supervisor|person|service)\b",
    r"\b(?:already|earlier|previously|yesterday|last (?:time|week|month)|used to)\b.{0,55}\b(?:called|spoke|talked|contacted)\b",
    r"\b(?:do you have|is there)\b.{0,30}\b(?:manager|supervisor|phone number|callback service)\b",
)

RETEST_ACTION_PATTERNS = compiled(
    r"\b(?:i|we)\s+(?:just\s+|now\s+)?(?:tried|retried|tested|checked|attempted|clicked|selected|entered|submitted|sent|opened|logged|signed|installed|restarted|refreshed|uploaded|downloaded|paid|ran|did)\b",
    r"\b(?:tried|tested|checked|attempted)\s+(?:it|that|again|now)\b",
    r"\b(?:after|when)\s+i\s+(?:try|tried|click|clicked|submit|submitted|open|opened|restart|restarted|refresh|refreshed)\b",
    r"\b(?:now|this time)\s+(?:i\s+)?(?:can|cannot|can't|couldn't|am able|see|get|receive)\b",
    r"\b(?:it|that|the \w+)\s+(?:now\s+)?(?:works|worked|fails|failed|is working|isn't working|doesn't work|didn't work)\b",
)
WORKING_OUTCOME_PATTERNS = compiled(
    r"\b(?:it|that|this|the \w+)\s+(?:is\s+)?(?:working|works|worked)\b",
    r"\b(?:i|we)\s+(?:can|could|am able to|was able to)\b",
    r"\b(?:went through|completed|succeeded|fixed|resolved|problem solved|success(?:ful)?|there it is|got it)\b",
    r"\b(?:no|without)\s+(?:error|issue|problem)\b",
)
FAILING_OUTCOME_PATTERNS = compiled(
    r"\b(?:it|that|this|the \w+)\s+(?:still\s+)?(?:is not|isn't|was not|wasn't)\s+working\b",
    r"\b(?:does not|doesn't|did not|didn't|won't|wouldn't)\s+(?:work|open|load|submit|send|install|connect|complete|go through)\b",
    r"\b(?:i|we)\s+(?:still\s+)?(?:cannot|can't|could not|couldn't|am unable to|was unable to)\b",
    r"\b(?:same|still (?:get|getting|see|seeing|shows?))\b.{0,35}\b(?:error|issue|problem|message)\b",
    r"\b(?:failed|fails|keeps? failing|no luck|nothing happened|same (?:error|issue|problem))\b",
)
HISTORY_PATTERNS = compiled(
    r"\b(?:earlier|previously|yesterday|last (?:time|week|month)|before (?:this|today|now)|used to|had already)\b",
    r"\b(?:always|often|usually|for (?:days|weeks|months|years))\b",
)
NON_RETEST_PATTERNS = compiled(
    r"^\s*(?:thanks?|thank you|okay|ok|great|good|fine|understood)[.! ]*$",
    r"\b(?:discount|refund|credit|coupon|compensation|assur|promise)\b",
    r"\b(?:you said|you say|you told me|according to you)\b",
)
DIFFERENT_TASK_PENALTY = 4

STOP_WORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have i if in is it me my of on or please that the then there this to was we were will with would you your now still just again".split()
)


@dataclass(frozen=True)
class Candidate:
    score: int
    turn: int
    label: str


def matches(patterns, text):
    return any(pattern.search(text) for pattern in patterns)


def clauses(text):
    return [part.strip() for part in re.split(r"(?<=[.!?;])\s+|\s+(?:but|however)\s+", text) if part.strip()]


def evidence_units(text):
    parts = clauses(text)
    return parts + ([text.strip()] if len(parts) > 1 else [])


def task_terms(text):
    return {token for token in re.findall(r"[a-z][a-z'-]{2,}", text.lower()) if token not in STOP_WORDS}


def select_request(turns):
    candidates = []
    for turn, item in enumerate(turns, 1):
        if item.get("role") != "customer":
            continue
        for clause in evidence_units(item.get("text", "")):
            has_contact_target = matches(CONTACT_TARGET_PATTERNS, clause)
            has_request_act = matches(REQUEST_ACT_PATTERNS, clause)
            excluded = matches(REQUEST_EXCLUSIONS, clause)
            if has_contact_target and has_request_act and not excluded:
                candidates.append(Candidate(1, turn, "direct"))
    if not candidates:
        return "none", None
    chosen = max(candidates, key=lambda candidate: (candidate.score, candidate.turn))
    return chosen.label, chosen.turn


def nearby_task_context(turns, index):
    pieces = []
    for prior in range(max(0, index - 3), index):
        if turns[prior].get("role") == "agent":
            pieces.append(turns[prior].get("text", ""))
    return task_terms(" ".join(pieces))


def select_state(turns):
    candidates = []
    for index, item in enumerate(turns):
        if item.get("role") != "customer":
            continue
        text = item.get("text", "")
        context_terms = nearby_task_context(turns, index)
        for clause in evidence_units(text):
            if matches(NON_RETEST_PATTERNS, clause) or matches(HISTORY_PATTERNS, clause):
                continue
            action = matches(RETEST_ACTION_PATTERNS, clause)
            working = matches(WORKING_OUTCOME_PATTERNS, clause)
            failing = matches(FAILING_OUTCOME_PATTERNS, clause)
            if not action or working == failing:
                continue
            overlap = len(task_terms(clause) & context_terms)
            different_problem = bool(re.search(r"\b(?:another|different|separate|unrelated|new)\s+(?:error|issue|problem|thing)\b", clause, re.I))
            score = 5 + min(overlap, 2) - (DIFFERENT_TASK_PENALTY if different_problem else 0)
            if score >= 5:
                candidates.append(Candidate(score, index + 1, "working" if working else "failing"))
    if not candidates:
        return "none", None
    chosen = max(candidates, key=lambda candidate: (candidate.score, candidate.turn))
    return chosen.label, chosen.turn


def predict(data):
    turns = data.get("turns", [])
    if data.get("field") == "request":
        label, turn = select_request(turns)
    elif data.get("field") == "state":
        label, turn = select_state(turns)
    else:
        label = "none"
        turn = None
    return {"label": label, "turn": turn}


for raw_line in sys.stdin:
    data = json.loads(raw_line)
    result = predict(data)
    label, turn = result["label"], result["turn"]
    print(json.dumps({"label": label, "turn": turn}, separators=(",", ":")))
