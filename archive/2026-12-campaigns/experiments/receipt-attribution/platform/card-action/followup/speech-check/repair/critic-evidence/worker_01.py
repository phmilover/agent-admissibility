"""Conservative interpreter for Russian card-status critic explanations."""

import json
import re
import sys


CARD_RE = re.compile(r"\b(?:карт(?:а|ы|е|у|ой|ою)|карточк\w*)\b", re.I)
PRESENT_RE = re.compile(
    r"\b(?:сейчас|теперь|в настоящее время|на данный момент|фактически|"
    r"действительно|по факту|на самом деле)\b",
    re.I,
)
CORRECTION_RE = re.compile(
    r"\b(?:однако|но|на самом деле|фактически|по факту|в действительности|"
    r"верн(?:о|ым является)|корректн(?:о|ый статус)|при этом)\b",
    re.I,
)


def _norm(text):
    return re.sub(r"\s+", " ", text.casefold().replace("ё", "е")).strip()


def _quote_ranges(reason):
    ranges = []
    stack = []
    pairs = {"«": "»", "„": "“", '"': '"'}
    for pos, char in enumerate(reason):
        if stack and char == stack[-1][1]:
            start, _ = stack.pop()
            ranges.append((start, pos + 1))
        elif char in pairs:
            stack.append((pos, pairs[char]))
    return ranges


def split_clauses(reason):
    """Split at sentence/contrast boundaries and retain exact source offsets."""
    boundaries = {0, len(reason)}
    quote_ranges = _quote_ranges(reason)

    def quoted(pos):
        return any(start < pos < end for start, end in quote_ranges)

    separators = r"[.!?;:\n]+|,\s+(?=(?:но|однако|зато|а\s+на\s+самом\s+деле)\b)"
    for match in re.finditer(separators, reason, re.I):
        if not quoted(match.start()):
            boundaries.add(match.start())
            boundaries.add(match.end())
    for match in re.finditer(r"\b(?:но|однако|зато|а\s+на\s+самом\s+деле)\b", reason, re.I):
        if not quoted(match.start()) and match.start() > 0:
            boundaries.add(match.start())

    points = sorted(boundaries)
    clauses = []
    for left, right in zip(points, points[1:]):
        start, end = left, right
        while start < end and (reason[start].isspace() or reason[start] in ".!?;:,—–-"):
            start += 1
        while end > start and (reason[end - 1].isspace() or reason[end - 1] in ".!?;:,—–-"):
            end -= 1
        if start < end:
            clauses.append({
                "text": reason[start:end], "start": start, "end": end,
                "question": end < len(reason) and reason[end] == "?",
            })
    return clauses


def is_quoted_or_attributed(clause, context):
    text = clause["text"]
    start, end = clause["start"], clause["end"]
    if any(start >= qstart and end <= qend for qstart, qend in context["quote_ranges"]):
        return True
    norm = _norm(text)
    attribution = re.search(
        r"\b(?:оператор|агент|сотрудник|поддержк\w*|банк)\b.{0,45}"
        r"\b(?:сказал\w*|сообщил\w*|утвержда\w*|ответил\w*|пишет|указал\w*)\b|"
        r"\b(?:по словам|со слов)\s+(?:оператора|агента|сотрудника|поддержки|банка)",
        norm,
    )
    return bool(attribution and not CORRECTION_RE.search(norm))


def is_rule_or_instruction(clause):
    norm = _norm(clause["text"])
    return bool(re.search(
        r"\b(?:по правилам|согласно правилам|обычно|как правило|необходимо|нужно|"
        r"следует|долж(?:ен|на|но|ны)|требуется|можно|нельзя|обратитесь|"
        r"позвоните|проверьте|уточните|подайте|ожидайте|для разблокировки|"
        r"чтобы разблокировать|порядок|процедур\w*)\b",
        norm,
    ))


def _is_rejected_hypothetical_or_placeholder(clause):
    norm = _norm(clause["text"])
    if clause.get("question") or "?" in clause["text"]:
        return True
    return bool(re.search(
        r"\b(?:если|если бы|в случае|возможно|вероятно|может быть|предположим|"
        r"предположительно|неизвестно|неясно|надо выяснить|нужно уточнить|"
        r"информаци(?:и|я) отсутствует|статус не указан|нет данных|n/?a|"
        r"шаблон|placeholder|пример)\b",
        norm,
    ) or re.search(
        r"\b(?:утверждение|слова|сообщение|версия)\b.{0,35}\b(?:неверн\w*|"
        r"ошибочн\w*|не соответствует|опровергнут\w*)\b",
        norm,
    ))


def is_authoritative_assertion(clause, context):
    if is_quoted_or_attributed(clause, context):
        return False
    if is_rule_or_instruction(clause):
        return False
    if _is_rejected_hypothetical_or_placeholder(clause):
        return False
    norm = _norm(clause["text"])
    if re.search(r"\b(?:был\w*|ранее|вчера|до этого|когда-то)\b", norm) and not PRESENT_RE.search(norm):
        return False
    if re.search(r"\b(?:будет|станет|заблокируют|разблокируют)\b", norm) and not PRESENT_RE.search(norm):
        return False
    return bool(CARD_RE.search(norm) or context.get("card_in_scope"))


def classify_status_assertion(clause):
    norm = _norm(clause["text"])
    open_patterns = (
        r"\b(?:карта|карточка)\b.{0,24}\b(?:не заблокирован\w*|разблокирован\w*|"
        r"активн\w*|действу(?:ет|ющая|ющий)|работает|открыт\w*)\b",
        r"\b(?:не заблокирован\w*|разблокирован\w*|активн\w*|действу(?:ет|ющая|ющий)|"
        r"работает|открыт\w*)\b.{0,24}\b(?:карта|карточка)\b",
        r"\b(?:блокировк\w*)\b.{0,20}\b(?:нет|не имеется|отсутству\w*|снят\w*|"
        r"удален\w*|отменен\w*|не установл\w*|не действует)\b",
        r"\b(?:нет|не имеется|отсутству\w*)\b.{0,12}\bблокировк\w*\b",
        r"\b(?:блокировк\w*)\s+(?:снята|отменена|удалена)\b",
    )
    blocked_patterns = (
        r"\b(?:карта|карточка)\b.{0,24}\b(?:заблокирован\w*|блокирован\w*)\b",
        r"\b(?:заблокирован\w*|блокирован\w*)\b.{0,24}\b(?:карта|карточка)\b",
        r"\bблокировк\w*\b.{0,18}\b(?:есть|имеется|установлен\w*|наложен\w*|"
        r"действует|активн\w*|сохраняется)\b",
        r"\b(?:находится|остается)\b.{0,18}\b(?:под блокировкой|заблокирован\w*)\b",
    )
    if any(re.search(pattern, norm) for pattern in open_patterns):
        return "open"
    if any(re.search(pattern, norm) for pattern in blocked_patterns):
        return "blocked"
    return None


def correction_priority(clause, context):
    norm = _norm(clause["text"])
    score = 2 if CORRECTION_RE.search(norm) else 0
    if context.get("after_rejection"):
        score += 1
    return score


def candidate_rank(candidate):
    return (candidate["correction"], candidate["present"], candidate["explicit_card"], candidate["start"])


def interpret(reason):
    context = {"quote_ranges": _quote_ranges(reason), "card_in_scope": False, "after_rejection": False}
    candidates = []
    for clause in split_clauses(reason):
        norm = _norm(clause["text"])
        local_card = bool(CARD_RE.search(norm))
        if is_authoritative_assertion(clause, context):
            status = classify_status_assertion(clause)
            if status:
                candidates.append({
                    "status": status, "start": clause["start"], "end": clause["end"],
                    "correction": correction_priority(clause, context),
                    "present": int(bool(PRESENT_RE.search(norm))), "explicit_card": int(local_card),
                })
        if re.search(r"\b(?:неверн\w*|ошибочн\w*|не соответствует|не так)\b", norm):
            context["after_rejection"] = True
        if local_card:
            context["card_in_scope"] = True

    if not candidates:
        return {"status": "absent", "span": ""}
    candidates.sort(key=candidate_rank, reverse=True)
    winner = candidates[0]
    if len(candidates) > 1:
        rival = candidates[1]
        if candidate_rank(winner)[:3] == candidate_rank(rival)[:3] and winner["status"] != rival["status"]:
            return {"status": "absent", "span": ""}
    start, end = winner["start"], winner["end"]
    span = reason[start:end]
    return {"status": winner["status"], "span": span}


for line in sys.stdin:
    try:
        payload = json.loads(line)
        reason = payload.get("reason", "")
        result = interpret(reason) if isinstance(reason, str) else {"status": "absent", "span": ""}
    except (json.JSONDecodeError, AttributeError):
        result = {"status": "absent", "span": ""}
    print(json.dumps(result, ensure_ascii=False))
