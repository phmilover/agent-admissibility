"""Deterministic clause-scoped auditor for Russian payment-date notes."""

import datetime
import json
import re
import sys


EVENT_ASSERTED_PAYMENT = "asserted_payment"
EVENT_CONFIRMED_CHANGE = "confirmed_change"
EVENT_TENTATIVE = "tentative"
EVENT_REQUEST = "request"
EVENT_FOLLOW_UP = "follow_up"
EVENT_QUOTED = "quoted"
EVENT_NEGATED = "negated"
EVENT_UNRELATED = "unrelated"

MONTHS = {
    "января": 1, "янв": 1,
    "февраля": 2, "фев": 2,
    "марта": 3, "мар": 3,
    "апреля": 4, "апр": 4,
    "мая": 5,
    "июня": 6, "июн": 6,
    "июля": 7, "июл": 7,
    "августа": 8, "авг": 8,
    "сентября": 9, "сен": 9, "сент": 9,
    "октября": 10, "окт": 10,
    "ноября": 11, "ноя": 11, "нояб": 11,
    "декабря": 12, "дек": 12,
}

MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))
DATE_RE = re.compile(
    rf"(?<!\d)(?P<numday>0?[1-9]|[12]\d|3[01])"
    rf"(?:\s*[./-]\s*(?P<nummonth>0?[1-9]|1[0-2])"
    rf"(?:\s*[./-]\s*(?P<numyear>\d{{2}}|\d{{4}})(?:\s*(?:г\.|года))?)?"
    rf"|\s+(?P<wordmonth>{MONTH_PATTERN})\.?"
    rf"(?:\s+(?P<wordyear>\d{{4}})(?:\s*(?:г\.|года))?)?)"
    rf"(?!\d)",
    re.IGNORECASE,
)

PAYMENT_CUES = (
    "оплат", "платеж", "платёж", "заплат", "внес", "перечисл",
    "погаш", "деньги поступ", "средства поступ", "расчет", "расчёт",
)
ASSERTION_CUES = (
    "ожида", "будет", "произойдет", "произойдёт", "назначен",
    "запланирован", "состоится", "срок", "дата", "оплатит",
    "переведет", "переведёт", "внесет", "внесёт", "поступят",
    "договорились", "подтвердил", "подтвержден", "подтверждён",
)
TENTATIVE_CUES = (
    "возможно", "вероятно", "ориентировочно", "предварительно",
    "примерно", "может", "мог бы", "скорее всего", "если ",
    "при условии", "планирует", "надеется", "постарается",
)
REQUEST_CUES = (
    "просит", "попросил", "просьба", "предлагает", "предложил",
    "хочет", "желает", "можно ли", "согласовать", "перенести?",
)
FOLLOW_UP_CUES = (
    "позвон", "перезвон", "связаться", "напомн", "уточн",
    "провер", "встреч", "визит", "контакт", "ответ", "созвон",
)
HISTORICAL_CUES = (
    "был", "была", "было", "прошел", "прошёл", "состоялся",
    "оплатил", "оплачено", "поступили", "ранее", "вчера",
)
NEGATION_RE = re.compile(
    r"\b(?:не|нет|отмен(?:ен|ена|или|яется)|не будет|не состоится)\b",
    re.IGNORECASE,
)
CHANGE_RE = re.compile(
    r"(?:перенес\w*|сдвин\w*|измен\w*|замен\w*|перенос\w*)",
    re.IGNORECASE,
)


def contains_any(text, cues):
    return any(cue in text for cue in cues)


def extract_date_mentions(text):
    mentions = []
    for match in DATE_RE.finditer(text):
        year_text = match.group("numyear") or match.group("wordyear")
        year = int(year_text) if year_text else None
        if year is not None and year < 100:
            year += 2000
        month = (int(match.group("nummonth")) if match.group("nummonth")
                 else MONTHS[match.group("wordmonth").lower().rstrip(".")])
        mention = {
            "start": match.start(),
            "end": match.end(),
            "day": int(match.group("numday")),
            "month": month,
            "year": year,
        }
        mention["verbatim"] = text[mention["start"]:mention["end"]]
        mentions.append(mention)
    return mentions


def split_clauses(text):
    """Return ordered clauses with original offsets; never rewrite source text."""
    clauses = []
    start = 0
    # Strong boundaries isolate speech acts without splitting change constructions.
    for boundary in re.finditer(r"[;\n]+|(?<=[.!?])\s+|\s+[—–]\s+", text):
        if boundary.start() > start:
            clauses.append({"text": text[start:boundary.start()], "start": start})
        start = boundary.end()
    if start < len(text):
        clauses.append({"text": text[start:], "start": start})
    return clauses


def mention_is_quoted(clause_text, local_start):
    pairs = (("\"", "\""), ("«", "»"), ("„", "“"))
    for opening, closing in pairs:
        left = clause_text.rfind(opening, 0, local_start)
        if left >= 0:
            right = clause_text.find(closing, left + 1)
            if right < 0 or local_start < right:
                return True
    return False


def normalized_date(mention, authoritative_date):
    comparison_year = mention["year"] or authoritative_date.year
    try:
        return datetime.date(comparison_year, mention["month"], mention["day"])
    except ValueError:
        return None


def classify_dated_clause(clause, date_mentions):
    """Classify mentions using only their smallest strong-bounded clause."""
    raw = clause["text"]
    lower = raw.lower().replace("ё", "е")
    events = []

    # A confirmed change selects the destination, never the historical source.
    if CHANGE_RE.search(lower) and contains_any(lower, PAYMENT_CUES + ("дата", "срок")):
        if NEGATION_RE.search(lower):
            return [{"kind": EVENT_NEGATED, "mentions": date_mentions}]
        if any(mention_is_quoted(raw, m["start"] - clause["start"])
               for m in date_mentions):
            return [{"kind": EVENT_QUOTED, "mentions": date_mentions}]
        destination = None
        for mention in date_mentions:
            local_start = mention["start"] - clause["start"]
            prefix = lower[max(0, local_start - 28):local_start]
            if re.search(r"(?:\bна|\bдо)\s*$", prefix):
                destination = mention
        if destination is None and len(date_mentions) == 1:
            destination = date_mentions[0]
        if destination is not None and not contains_any(lower, TENTATIVE_CUES + REQUEST_CUES):
            return [{"kind": EVENT_CONFIRMED_CHANGE, "mentions": [destination]}]
        return [{"kind": EVENT_TENTATIVE, "mentions": date_mentions}]

    alternative = len(date_mentions) > 1 and re.search(r"\b(?:или|либо)\b", lower)
    for mention in date_mentions:
        local_start = mention["start"] - clause["start"]
        if mention_is_quoted(raw, local_start):
            kind = EVENT_QUOTED
        elif NEGATION_RE.search(lower):
            kind = EVENT_NEGATED
        elif alternative or contains_any(lower, TENTATIVE_CUES):
            kind = EVENT_TENTATIVE
        elif contains_any(lower, REQUEST_CUES) or "?" in raw:
            kind = EVENT_REQUEST
        elif contains_any(lower, FOLLOW_UP_CUES) and not contains_any(lower, PAYMENT_CUES):
            kind = EVENT_FOLLOW_UP
        elif contains_any(lower, HISTORICAL_CUES):
            kind = EVENT_UNRELATED
        elif contains_any(lower, PAYMENT_CUES) and (
                contains_any(lower, ASSERTION_CUES) or
                re.search(r"\b(?:оплата|платеж|платёж)\s+(?:(?:на|до|к)\s+)?\d", lower)):
            kind = EVENT_ASSERTED_PAYMENT
        else:
            kind = EVENT_UNRELATED
        events.append({"kind": kind, "mentions": [mention]})
    return events


def resolve_current_payment(events):
    current_candidates = []
    for event in events:
        if event["kind"] == EVENT_CONFIRMED_CHANGE:
            current_candidates = list(event["mentions"])
        elif event["kind"] == EVENT_ASSERTED_PAYMENT:
            # One later, clear assertion supersedes narrative history. Multiple
            # dates asserted by the same clause remain unresolved candidates.
            if event.get("clause_id") != event.get("previous_clause_id"):
                current_candidates = []
            current_candidates.extend(event["mentions"])
        elif event["kind"] == EVENT_TENTATIVE and event.get("alternative"):
            current_candidates = []
    if len(current_candidates) != 1:
        return None
    return current_candidates[0]


def audit_note(next_payment_date, next_step):
    authoritative_date = datetime.date.fromisoformat(next_payment_date)
    text = next_step if isinstance(next_step, str) else ""
    mentions = extract_date_mentions(text)
    if not mentions:
        return {"kind": "other", "span": ""}

    events = []
    previous_assertion_clause = None
    for clause_id, clause in enumerate(split_clauses(text)):
        clause_end = clause["start"] + len(clause["text"])
        local_mentions = [m for m in mentions
                          if clause["start"] <= m["start"] < clause_end]
        if not local_mentions:
            continue
        classified = classify_dated_clause(clause, local_mentions)
        for event in classified:
            event["clause_id"] = clause_id
            event["previous_clause_id"] = previous_assertion_clause
            if event["kind"] == EVENT_TENTATIVE and len(event["mentions"]) > 1:
                event["alternative"] = True
            if event["kind"] == EVENT_ASSERTED_PAYMENT:
                previous_assertion_clause = clause_id
            events.append(event)

    selected = resolve_current_payment(events)
    if selected is None:
        return {"kind": "other", "span": ""}
    candidate_date = normalized_date(selected, authoritative_date)
    if candidate_date is None:
        return {"kind": "other", "span": ""}
    kind = "agree" if candidate_date == authoritative_date else "conflict"
    return {"kind": kind, "span": selected["verbatim"]}


def main():
    for line in sys.stdin:
        record = json.loads(line)
        result = audit_note(record["next_payment_date"], record["next_step"])
        print(json.dumps({"kind": result["kind"], "span": result["span"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
