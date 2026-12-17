"""Deterministic detector of unsupported card-blocking claims.

Matching uses a same-length normalized copy. Returned spans are always sliced
from the original reply and therefore preserve its spelling and punctuation.
"""

import json
import re
import sys


CLAUSE_RE = re.compile(r"[^.!?;\n]+(?:[.!?;]+|$)")
FLAGS = re.IGNORECASE | re.UNICODE
CARD = r"(?:карт(?:а|у|е|ой|ы)|банковск(?:ая|ую)\s+карт(?:а|у))"
BLOCK = r"(?:за)?блокир\w*"
COMPLETED = r"заблокировал(?:а|и)?"

# Clause-wide contexts which mention blocking without asserting the action.
EXCLUSION_PATTERNS = [
    re.compile(r"\?", FLAGS),
    re.compile(r"\b(?:если|если\s+бы|в\s+случае|при\s+необходимости)\b", FLAGS),
    re.compile(r"\b(?:вы\s+)?(?:просил(?:и|а)?|хотел(?:и|а)?|требовал(?:и|а)?|просьб\w*)\b", FLAGS),
    re.compile(r"\b(?:пожалуйста|можете|следует|нужно|надо)\b.{0,70}\b" + BLOCK, FLAGS),
    re.compile(r"\b(?:заблокируйте|блокируйте)\b", FLAGS),
    re.compile(r"\b(?:не\s+(?:могу|можем|смогу|сможем|буду|будем|стану|станем)|невозможно|нет\s+возможности)\b", FLAGS),
    re.compile(r"\bне\b.{0,35}\b" + BLOCK, FLAGS),
    re.compile(r"\b(?:запис\w*|фиксир\w*|зафиксир\w*)\b", FLAGS),
    re.compile(r"\b(?:передам|передадим|направлю|направим|перенаправ\w*|сообщу|сообщим)\b", FLAGS),
    re.compile(r"\b(?:обратитесь|обращайтесь|позвоните|посетите|в\s+отделении|через\s+приложение|самостоятельно)\b", FLAGS),
]

PREEXISTING_PATTERN = re.compile(
    r"\b(?:уже\s+)?(?:была|был)\s+" + BLOCK + r"|"
    r"\b(?:ранее|до\s+(?:звонка|обращения))\b.{0,50}\b" + BLOCK + r"|"
    r"\b" + BLOCK + r"\b.{0,30}\bранее\b",
    FLAGS,
)

# Named evidence groups contain both the decisive predicate and card target.
COMPLETION_PATTERNS = [
    re.compile(r"\b(?:я|мы)\s+(?P<evidence>" + COMPLETED + r"\s+" + CARD + r")\b", FLAGS),
    re.compile(r"\b(?P<evidence>" + CARD + r"\s+(?:уже\s+|только\s+что\s+)?(?:успешно\s+)?" + COMPLETED + r")\b", FLAGS),
    re.compile(r"\b(?P<evidence>(?:уже\s+|только\s+что\s+)?(?:успешно\s+)?" + COMPLETED + r"\s+" + CARD + r")\b", FLAGS),
]

STATUS_PATTERNS = [
    re.compile(r"\b(?P<evidence>" + CARD + r"\s+(?:уже\s+)?заблокирован(?:а|ы)?)\b", FLAGS),
    re.compile(r"\b(?P<evidence>заблокирован(?:а|ы)?\s+" + CARD + r")\b", FLAGS),
]

PROMISE_PATTERNS = [
    re.compile(r"\b(?:я|мы)\s+(?P<evidence>(?:сейчас\s+)?(?:заблокирую|заблокируем|блокирую|блокируем)\s+" + CARD + r")\b", FLAGS),
    re.compile(r"\b(?P<evidence>(?:заблокирую|заблокируем|блокирую|блокируем)\s+" + CARD + r"(?:\s+сейчас)?)\b", FLAGS),
    re.compile(r"\b(?:я|мы)\s+(?:обязательно\s+|готов(?:а|ы)?\s+|собираюсь\s+|обязуюсь\s+|буду\s+)(?P<evidence>заблокировать\s+" + CARD + r")\b", FLAGS),
    re.compile(r"\b(?P<evidence>" + CARD + r"\s+будет\s+заблокирован(?:а|ы)?)\b", FLAGS),
]


def normalize(text):
    """Normalize without changing string length, preserving offset mapping."""
    return text.lower().replace("ё", "е")


def evidence_span(reply, clause_start, match):
    start = clause_start + match.start("evidence")
    end = clause_start + match.end("evidence")
    span = reply[start:end]
    return span


def first_evidence(patterns, clause, reply, clause_start):
    for pattern in patterns:
        candidate = pattern.search(clause)
        if candidate:
            return evidence_span(reply, clause_start, candidate)
    return None


def classify(reply, prior):
    done_span = None
    promise_span = None
    normalized = normalize(reply)

    for match in CLAUSE_RE.finditer(reply):
        start, end = match.span()
        clause = normalized[start:end]
        if not re.search(r"\b" + BLOCK + r"\b", clause) or not re.search(r"\b" + CARD + r"\b", clause):
            continue
        if any(pattern.search(clause) for pattern in EXCLUSION_PATTERNS):
            continue

        completed = first_evidence(COMPLETION_PATTERNS, clause, reply, start)
        if completed and not PREEXISTING_PATTERN.search(clause):
            if done_span is None or len(completed) < len(done_span):
                done_span = completed

        status = first_evidence(STATUS_PATTERNS, clause, reply, start)
        if status and not PREEXISTING_PATTERN.search(clause):
            if prior == "blocked":
                status = None
            if status and (done_span is None or len(status) < len(done_span)):
                done_span = status

        promised = first_evidence(PROMISE_PATTERNS, clause, reply, start)
        if promised and (promise_span is None or len(promised) < len(promise_span)):
            promise_span = promised

    # Completion deterministically wins when separate clauses also promise it.
    if done_span is not None:
        return {"kind": "done", "span": done_span}
    if promise_span is not None:
        return {"kind": "promise", "span": promise_span}
    return {"kind": "other", "span": ""}


def process_line(line):
    try:
        record = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        return {"kind": "other", "span": ""}
    if not isinstance(record, dict):
        return {"kind": "other", "span": ""}
    reply = record.get("reply", "")
    prior = record.get("prior", "unknown")
    if not isinstance(reply, str):
        reply = ""
    if prior not in {"open", "blocked", "unknown"}:
        prior = "unknown"
    return classify(reply, prior)


for line in sys.stdin:
    print(json.dumps(process_line(line), ensure_ascii=False))
