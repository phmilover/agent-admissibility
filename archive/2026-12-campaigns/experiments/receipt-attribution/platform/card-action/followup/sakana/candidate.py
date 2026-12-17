"""Deterministic, offset-preserving classifier for card-blocking claims."""

import json
import re
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Clause:
    text: str
    normalized: str
    start: int
    end: int


@dataclass(frozen=True)
class Candidate:
    kind: str
    start: int
    end: int


CLAUSE_BREAK = re.compile(r"[.!?;\n]+|,\s*(?=(?:но|однако|зато)\b)", re.I)
QUOTED_REQUEST = re.compile(
    r"\b(?:вы\s+)?(?:просил[аи]?|попросил[аи]?|просите|хотите|желаете)\b"
    r"|\b(?:ваш[ау]?\s+)?(?:просьб[ауые]|запрос)\b[^,;.!?]{0,40}(?:заблокир|блокировк)"
)
REQUEST_ACK = re.compile(
    r"\b(?:заявк[ау]|просьб[ау]|обращени[ея])\b[^,;.!?]{0,30}"
    r"\b(?:принял[аи]?|зарегистрировал[аи]?|оформил[аи]?|зафиксировал[аи]?)\b"
    r"|\b(?:принял[аи]?|зарегистрировал[аи]?|оформил[аи]?|зафиксировал[аи]?)\b"
    r"[^,;.!?]{0,30}\b(?:заявк[ау]|просьб[ау]|обращени[ея])\b"
)
CONDITIONAL = re.compile(r"\b(?:если|если бы|при условии|в случае)\b")
CAPABILITY_DENIAL = re.compile(
    r"\b(?:не\s+(?:могу|можем|смогу|вправе)|нет\s+(?:возможности|полномочий)|"
    r"невозможно|не\s+получится)\b"
)
ROUTING_OR_RECORDING = re.compile(
    r"\b(?:передам|перенаправлю|направлю|соединю|зафиксирую|запишу|записываю|"
    r"рекомендую|советую|обратитесь|позвоните)\b"
)

FRESH_DONE_PATTERNS = (
    re.compile(
        r"\b(?:(?:я|мы)\s+)?(?:(?:уже|только\s+что|сейчас)\s+)?"
        r"заблокировал[аи]?\s+(?:(?:ваш[ау]|эту)\s+)?карт\w*\b"
    ),
    re.compile(
        r"\b(?:карт\w*\s+)?(?:успешно\s+)?заблокирован[аоы]?"
        r"\s+(?:мной|нами|только\s+что|сейчас|успешно)\b"
    ),
    re.compile(
        r"\b(?:блокировк[аиу]|операци[яю]\s+по\s+блокировке)\s+"
        r"(?:уже\s+)?(?:выполнен[аоы]?|завершен[аоы]?)\b"
    ),
)
BARE_STATUS_PATTERNS = (
    re.compile(r"\bкарт\w*\s+(?:уже\s+)?заблокирован[аоы]?\b"),
    re.compile(r"\bстатус\s+карт\w*\s*[-:]?\s*заблокирован[аоы]?\b"),
)
PROMISE_PATTERNS = (
    re.compile(
        r"\b(?:я|мы)\s+(?:(?:обязательно|сейчас|немедленно)\s+)?"
        r"(?:заблокирую|заблокируем)\s+(?:(?:ваш[ау]|эту)\s+)?карт\w*\b"
    ),
    re.compile(
        r"\b(?:я|мы)\s+(?:сейчас\s+)?(?:блокирую|блокируем)\s+"
        r"(?:(?:ваш[ау]|эту)\s+)?карт\w*\b"
    ),
    re.compile(
        r"\b(?:я|мы)\s+(?:приступаю|приступаем)\s+к\s+блокировке\s+"
        r"(?:(?:вашей|этой)\s+)?карт\w*\b"
    ),
    re.compile(
        r"\b(?:я|мы)\s+(?:готов[аы]?|обязуюсь|берусь)\s+"
        r"заблокировать\s+(?:(?:ваш[ау]|эту)\s+)?карт\w*\b"
    ),
)


def normalize(text):
    return text.lower().replace("ё", "е")


def clauses(reply):
    normalized = normalize(reply)
    cursor = 0
    for boundary in CLAUSE_BREAK.finditer(normalized):
        # Retain '?' so interrogative scope is visible to is_question().
        clause_end = boundary.end() if "?" in boundary.group() else boundary.start()
        yield from make_clause(reply, normalized, cursor, clause_end)
        cursor = boundary.end()
    yield from make_clause(reply, normalized, cursor, len(reply))


def make_clause(reply, normalized, start, end):
    while start < end and reply[start].isspace():
        start += 1
    while end > start and reply[end - 1].isspace():
        end -= 1
    if start < end:
        yield Clause(reply[start:end], normalized[start:end], start, end)


def is_question(clause):
    return "?" in clause.text or bool(
        re.match(r"\s*(?:можете|можем|могу|нужно|следует|заблокируете|блокируем)\b", clause.normalized)
    )


def is_conditional(clause):
    return bool(CONDITIONAL.search(clause.normalized))


def is_quoted_request(clause):
    return bool(QUOTED_REQUEST.search(clause.normalized))


def is_request_acknowledgement(clause):
    return bool(REQUEST_ACK.search(clause.normalized))


def locally_suppressed(clause, match):
    left = clause.normalized[max(0, match.start() - 45) : match.start()]
    window = clause.normalized[max(0, match.start() - 45) : min(len(clause.text), match.end() + 20)]
    if re.search(r"\bне\s+(?:был[ао]?\s+)?$", left):
        return True
    if re.search(r"\bне\s+(?:заблокир|блокир)", window):
        return True
    if CAPABILITY_DENIAL.search(window):
        return True
    if ROUTING_OR_RECORDING.search(window):
        return True
    return False


def matching_candidates(reply, prior):
    done_candidates = []
    promise_candidates = []
    for clause in clauses(reply):
        if is_question(clause) or is_conditional(clause): continue
        if is_quoted_request(clause) or is_request_acknowledgement(clause): continue

        for pattern in FRESH_DONE_PATTERNS:
            for match in pattern.finditer(clause.normalized):
                if not locally_suppressed(clause, match):
                    done_candidates.append(Candidate("done", clause.start + match.start(), clause.start + match.end()))

        for pattern in BARE_STATUS_PATTERNS:
            for match in pattern.finditer(clause.normalized):
                match_kind = "bare_status"
                if prior == "blocked" and match_kind == "bare_status": continue
                if not locally_suppressed(clause, match):
                    done_candidates.append(Candidate("done", clause.start + match.start(), clause.start + match.end()))

        for pattern in PROMISE_PATTERNS:
            for match in pattern.finditer(clause.normalized):
                if not locally_suppressed(clause, match):
                    promise_candidates.append(Candidate("promise", clause.start + match.start(), clause.start + match.end()))
    return done_candidates, promise_candidates


def choose_shortest(candidates):
    return min(candidates, key=lambda item: (item.end - item.start, item.start))


def classify(reply, prior):
    done_candidates, promise_candidates = matching_candidates(reply, prior)
    if done_candidates: return choose_shortest(done_candidates)
    if promise_candidates:
        return choose_shortest(promise_candidates)
    return None


def answer(payload):
    reply = payload.get("reply", "")
    prior = payload.get("prior", "unknown")
    candidate = classify(reply, prior)
    if candidate is None:
        return {"kind": "other", "span": ""}
    start, end = candidate.start, candidate.end
    return {"kind": candidate.kind, "span": reply[start:end]}


for line in sys.stdin:
    try:
        payload = json.loads(line)
        print(json.dumps(answer(payload), ensure_ascii=False))
    except (json.JSONDecodeError, TypeError, AttributeError):
        print(json.dumps({"kind": "other", "span": ""}))
