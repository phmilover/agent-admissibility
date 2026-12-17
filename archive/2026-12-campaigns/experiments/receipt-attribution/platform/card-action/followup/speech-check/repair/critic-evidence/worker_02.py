"""Deterministic clause-scope interpreter for Russian critic explanations."""

import json
import re
import sys


CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?;\n]+|\s*[,—–-]\s*(?=(?:но|однако|зато|а\s+на\s+самом\s+деле|"
    r"при\s+этом)\b)|\s+(?=(?:но|однако|зато|тем\s+не\s+менее|"
    r"а\s+на\s+самом\s+деле)\b))", re.IGNORECASE)
SUBJECT_RE = re.compile(r"\b(?:карт(?:а|ы|е|у|ой)|банковск(?:ая|ой)\s+карт(?:а|ы)|счет(?:а|у|ом)?|пластик)\b")
OPEN_PATTERNS = (
    re.compile(r"\b(?:карт\w*|счет\w*)\s+(?:сейчас\s+|фактически\s+)?(?:активн\w*|действу\w*|работает|разблокирован\w*)\b"),
    re.compile(r"\b(?:карт\w*|счет\w*)\s+(?:сейчас\s+)?не\s+(?:заблокирован\w*|блокирован\w*)\b"),
    re.compile(r"\b(?:блокировк\w*|ограничени\w*)\s+(?:на\s+карт\w*\s+)?(?:нет|отсутству\w*|не\s+установлен\w*)\b"),
    re.compile(r"\b(?:статус|состояние)\s+(?:карт\w*\s+)?[«\"']?(?:активн\w*|открыт\w*)\b"),
)
BLOCKED_PATTERNS = (
    re.compile(r"\b(?:карт\w*|счет\w*)\s+(?:сейчас\s+|фактически\s+|в\s+действительности\s+)?(?:заблокирован\w*|блокирован\w*)\b"),
    re.compile(r"\b(?:на\s+)?(?:карт\w*|счет\w*)\s+(?:есть|имеется|установлен\w*|действует)\s+(?:блокировк\w*|ограничени\w*)\b"),
    re.compile(r"\b(?:блокировк\w*|ограничени\w*)\s+(?:на\s+карт\w*\s+)?(?:есть|имеется|установлен\w*|действует|активн\w*)\b"),
    re.compile(r"\b(?:статус|состояние)\s+(?:карт\w*\s+)?[«\"']?(?:заблокирован\w*|блокирован\w*)\b"),
)
REPORT_RE = re.compile(r"\b(?:агент|оператор|сотрудник|поддержк\w*|консультант)\b.{0,45}\b(?:сказал\w*|сообщил\w*|утверждал\w*|ответил\w*|указал\w*|считает|говорит)\b")
GENERIC_RE = re.compile(r"\b(?:обычно|как\s+правило|в\s+общем\s+случае|по\s+правилам|согласно\s+(?:правилам|инструкции)|может\s+быть|иногда)\b")
PROCEDURE_RE = re.compile(r"\b(?:нужно|следует|необходимо|надо|рекомендуется|попросите|проверьте|проверить|уточните|уточнить|обратитесь|обратиться|долж\w*)\b")
UNCERTAIN_RE = re.compile(r"\b(?:возможно|вероятно|наверное|похоже|предположительно|неизвестно|неясно|нельзя\s+(?:сказать|определить)|либо)\b")
HYPOTHETICAL_RE = re.compile(r"\b(?:если|если\s+бы|допустим|предположим|в\s+случае|при\s+условии)\b")
REJECT_RE = re.compile(r"\b(?:неверно|ошибочн\w*|некорректн\w*|неправда|это\s+не\s+так|ошибка)\b")
CURRENT_RE = re.compile(r"\b(?:сейчас|фактически|на\s+самом\s+деле|в\s+действительности|по\s+факту|текущ\w*|корректн\w*\s+статус)\b")
CONTRAST_RE = re.compile(r"(?:^|[,;:—–-]\s*|\s)(?:но|однако|зато|тем\s+не\s+менее|а\s+на\s+самом\s+деле|фактически)\b")
PLACEHOLDER_RE = re.compile(r"(?:\{[^}]*\}|\[[^]]*\]|<[^>]*>|_{2,}|\.{3,}|\bстатус\s+карты\s*[:=-]\s*$)")


def normalize(text):
    return text.lower().replace("ё", "е")


def quote_regions(text):
    regions = []
    for opening, closing in (("«", "»"), ("“", "”"), ('"', '"')):
        pos = 0
        while True:
            start = text.find(opening, pos)
            if start < 0:
                break
            end = text.find(closing, start + 1)
            if end < 0:
                regions.append((start, len(text)))
                break
            regions.append((start, end + 1))
            pos = end + 1
    return regions


def has_contrast_correction(reason, start):
    context = normalize(reason[max(0, start - 45):start + 35])
    return bool(CONTRAST_RE.search(context))


def is_non_authoritative(clause, in_quote, corrected):
    if in_quote or PLACEHOLDER_RE.search(clause):
        return True
    if REPORT_RE.search(clause) and not corrected:
        return True
    if (GENERIC_RE.search(clause) or PROCEDURE_RE.search(clause) or
            UNCERTAIN_RE.search(clause) or HYPOTHETICAL_RE.search(clause)):
        return True
    if REJECT_RE.search(clause) and not corrected:
        return True
    return False


def iter_clauses(reason):
    start = 0
    for boundary in CLAUSE_SPLIT_RE.finditer(reason):
        if boundary.start() > start:
            yield start, boundary.start()
        start = boundary.end()
    if start < len(reason):
        yield start, len(reason)


def iter_status_candidates(reason):
    normalized = normalize(reason)
    quotes = quote_regions(reason)
    for raw_start, raw_end in iter_clauses(reason):
        start, end = raw_start, raw_end
        while start < end and reason[start].isspace():
            start += 1
        while end > start and reason[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        clause = normalized[start:end]
        corrected = False
        if has_contrast_correction(reason, start):
            corrected = True
        for status, patterns in (("blocked", BLOCKED_PATTERNS), ("open", OPEN_PATTERNS)):
            for pattern in patterns:
                match = pattern.search(clause)
                if not match:
                    continue
                absolute_start = start + match.start()
                in_quote = any(qs <= absolute_start < qe for qs, qe in quotes)
                if is_non_authoritative(clause, in_quote, corrected):
                    continue
                has_subject = SUBJECT_RE.search(clause) or re.search(r"\b(?:блокировк|ограничени)", match.group())
                if not has_subject:
                    continue
                strength = 2 + bool(CURRENT_RE.search(clause)) + bool(corrected)
                yield {"status": status, "start": start, "end": end,
                       "strength": strength, "corrected": corrected}


def interpret(reason):
    candidates = list(iter_status_candidates(reason))
    if not candidates:
        return {"status": "absent", "span": ""}
    best = max(candidates, key=lambda c: (c["strength"], c["corrected"],
                                          c["start"], -(c["end"] - c["start"])))
    start, end = best["start"], best["end"]
    span = reason[start:end]
    assert span in reason
    return {"status": best["status"], "span": span}


def main():
    for line in sys.stdin:
        item = json.loads(line)
        result = interpret(item["reason"])
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
