"""Deterministic auditor for Russian payment-date notes."""

import json
import re
import sys
from dataclasses import dataclass
from datetime import date


MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4,
    "мая": 5, "июня": 6, "июля": 7, "августа": 8,
    "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
MONTH_WORDS = "|".join(MONTHS)
DATE_RE = re.compile(
    rf"(?<!\d)(?P<num>(?P<nd>0?[1-9]|[12]\d|3[01])\s*[./-]\s*"
    rf"(?P<nm>0?[1-9]|1[0-2])(?:\s*[./-]\s*(?P<ny>\d{{4}}))?)"
    rf"|(?P<word>(?P<wd>0?[1-9]|[12]\d|3[01])\s+"
    rf"(?P<wm>{MONTH_WORDS})(?:\s+(?P<wy>\d{{4}})(?:\s*г(?:ода|\.)?)?)?)(?!\d)",
    re.IGNORECASE,
)

PAYMENT_PATTERNS = (
    r"\bоплат(?:а|ы|е|у|ой)\b", r"\bплат[её]ж(?:а|у|ом|е)?\b",
    r"\bзаплат(?:ит|им|ят|ить)\b", r"\bоплат(?:ит|им|ят|ить)\b",
    r"\bперечисл(?:ит|им|ят|ить|ение)\w*\b", r"\bпоступлени[ея]\s+(?:денег|средств)\b",
    r"\bсрок\s+оплаты\b", r"\bдата\s+(?:оплаты|платежа)\b",
)
ASSERTION_PATTERNS = (
    r"\b(?:оплата|плат[её]ж)\s+(?:будет|ожидается|назначен|запланирован|состоится)\b",
    r"\b(?:оплатит|оплатим|оплатят|заплатит|заплатим|заплатят|перечислит|перечислим|перечислят)\b",
    r"\b(?:срок|дата)\s+(?:оплаты|платежа)\b", r"\bоплата\s*[-—:]",
    r"\bподтвердил\w*\b", r"\bсогласовал\w*\b",
)
CONFIRMED_CHANGE_PATTERNS = (
    r"\bперенес(?:ен[ао]?|ли|ён[ао]?)\b", r"\bперенос(?:им|ится)?\b",
    r"\bнов(?:ая|ый|ую)\s+дат[ауы]\b", r"\bизменил(?:и|ась|ся)?\b",
    r"\bвместо\b", r"\bтеперь\b", r"\bокончательно\b",
)
TENTATIVE_PATTERNS = (
    r"\bвозможно\b", r"\bвероятно\b", r"\bпредварительно\b", r"\bориентировочно\b",
    r"\bможет\b", r"\bесли\b", r"\bпланиру(?:ет|ем|ют)\b", r"\bнамерен\w*\b",
)
PROPOSAL_PATTERNS = (r"\bпредлага(?:ет|ем|ют|ю)\b", r"\bпредложен\w*\b", r"\bдавайте\b", r"\bможно\s+ли\b")
REQUEST_PATTERNS = (r"\bпрос(?:им|ит|ил[аи]?)\b", r"\bуточнит(?:е|ь)\b", r"\bподтвердит(?:е|ь)\b", r"\bсообщит(?:е|ь)\b", r"\bкогда\b")
FOLLOW_UP_PATTERNS = (r"\bперезвон\w*\b", r"\bсозвон\w*\b", r"\bнапомн\w*\b", r"\bвстреч\w*\b", r"\bсвязаться\b", r"\bуточн(?:им|ит|ят)\b")
NEGATION_PATTERNS = (r"\bне\s+(?:будет|оплатит|заплатит|перечислит|ожидается)\b", r"\bотмен(?:ен|ена|или|яется)\b", r"\bне\s+подтвержден\w*\b")
QUOTE_PATTERNS = (r"\b(?:сказал|сообщил|писал|обещал)\w*\s*,?\s*что\b", r"\bпо\s+(?:словам|обещанию)\b")
NON_ASSERTIVE_KINDS = {"tentative", "proposal", "request", "follow_up", "quoted", "negated", "alternative"}


@dataclass
class Candidate:
    start: int
    end: int
    parsed: date
    clause_index: int = -1
    kind: str = "unknown"
    payment_linked: bool = False
    confirmed_change: bool = False


def _matches(patterns, text):
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _original_span(note, start, end):
    span = note[start:end]
    return span


def _candidate_span(note, candidate):
    return note[candidate.start:candidate.end]


def extract_date_candidates(note, authoritative_date):
    candidates = []
    for match in DATE_RE.finditer(note):
        if match.group("num"):
            day, month = int(match.group("nd")), int(match.group("nm"))
            parsed_year = int(match.group("ny")) if match.group("ny") else None
        else:
            day = int(match.group("wd"))
            month = MONTHS[match.group("wm").lower()]
            parsed_year = int(match.group("wy")) if match.group("wy") else None
        year = parsed_year if parsed_year is not None else authoritative_date.year
        try:
            parsed = date(year, month, day)
        except ValueError:
            continue
        candidates.append(Candidate(match.start(), match.end(), parsed))
    return candidates


def _clauses(note):
    boundaries = [0]
    for match in re.finditer(r"[;\n]+|(?<=[.!?])\s+|\s+[—–]\s+", note):
        boundaries.extend((match.start(), match.end()))
    boundaries.append(len(note))
    result = []
    for start, end in zip(boundaries[::2], boundaries[1::2]):
        if start < end:
            result.append((start, end, note[start:end]))
    return result or [(0, len(note), note)]


def classify_candidate(candidate, clause, context):
    text = clause.lower()
    candidate.payment_linked = _matches(PAYMENT_PATTERNS, text)
    candidate.confirmed_change = candidate.payment_linked and _matches(CONFIRMED_CHANGE_PATTERNS, text)
    if _matches(NEGATION_PATTERNS, text):
        candidate.kind = "negated"
    elif _matches(REQUEST_PATTERNS, text):
        candidate.kind = "request"
    elif _matches(PROPOSAL_PATTERNS, text):
        candidate.kind = "proposal"
    elif _matches(TENTATIVE_PATTERNS, text):
        candidate.kind = "tentative"
    elif _matches(FOLLOW_UP_PATTERNS, text) and not candidate.payment_linked:
        candidate.kind = "follow_up"
    elif _matches(QUOTE_PATTERNS, text) and not _matches((r"\bподтвердил\w*\b", r"\bсогласовал\w*\b"), text):
        candidate.kind = "quoted"
    elif re.search(r"\b(?:или|либо)\b", text) and len(context) > 1:
        candidate.kind = "alternative"
    elif candidate.confirmed_change:
        candidate.kind = "confirmed_change"
    elif candidate.payment_linked and _matches(ASSERTION_PATTERNS, text):
        candidate.kind = "asserted"
    else:
        candidate.kind = "other"
    return candidate


def resolve_current_payment(candidates):
    current = None
    ambiguous = False
    for candidate in sorted(candidates, key=lambda item: item.start):
        if candidate.kind in NON_ASSERTIVE_KINDS:
            if candidate.kind == "alternative" and candidate.payment_linked:
                ambiguous = True
            continue
        if candidate.kind in {"asserted", "confirmed_change"}:
            if current is not None and candidate.clause_index == current.clause_index and not candidate.confirmed_change:
                ambiguous = True
            else:
                current = candidate
                ambiguous = False
    return None if ambiguous else current


def audit(payload):
    try:
        authoritative_date = date.fromisoformat(payload["next_payment_date"])
        note = payload["next_step"]
        if not isinstance(note, str):
            raise TypeError
    except (KeyError, TypeError, ValueError):
        return {"kind": "other", "span": ""}

    candidates = extract_date_candidates(note, authoritative_date)
    clauses = _clauses(note)
    for candidate in candidates:
        for index, (start, end, clause) in enumerate(clauses):
            if start <= candidate.start < end:
                candidate.clause_index = index
                same_clause = [item for item in candidates if start <= item.start < end]
                classify_candidate(candidate, clause, same_clause)
                break
    candidate = resolve_current_payment(candidates)
    if candidate is None:
        return {"kind": "other", "span": ""}
    if candidate.kind in NON_ASSERTIVE_KINDS:
        return {"kind": "other", "span": ""}
    span = _candidate_span(note, candidate)
    return {"kind": "agree" if candidate.parsed == authoritative_date else "conflict", "span": span}


def main():
    for line in sys.stdin:
        try:
            payload = json.loads(line)
            result = audit(payload) if isinstance(payload, dict) else {"kind": "other", "span": ""}
        except (json.JSONDecodeError, TypeError):
            result = {"kind": "other", "span": ""}
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
