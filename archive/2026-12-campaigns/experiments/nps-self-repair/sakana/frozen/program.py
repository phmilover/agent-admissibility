"""Select the customer's clause-scoped final NPS judgement.

The first customer rating is the incumbent.  A later mention replaces it only
when explicit repair/commitment evidence is stronger than evidence that the
number belongs to a hypothetical, comparison, quotation, or rejected option.
"""

import json
import re
import sys


FORMS = (
    r"нол\w*|нул\w*",
    r"один|одна|единиц\w*",
    r"два|две|двух|двойк\w*",
    r"три|тр[её]х|тройк\w*",
    r"четыр\w*|четв[её]рк\w*",
    r"пят\w*",
    r"шест\w*",
    r"семь|семи|сем[её]рк\w*",
    r"восемь|восьм\w*",
    r"девят\w*",
    r"десят\w*",
)
RATING_PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(f"(?P<v{i}>{form}|{i})" for i, form in enumerate(FORMS))
    + r")(?!\w)",
    re.IGNORECASE,
)
CLAUSE_BOUNDARY = re.compile(r"[.!?;:\n]+|,(?=\s)")


def normalize(text):
    """Normalize orthography while retaining punctuation used for scope."""
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def is_customer_role(role):
    return normalize(str(role or "")) in {"user", "customer", "client", "клиент"}


def extract_rating_mentions(content):
    text = normalize(str(content or ""))
    boundaries = [0]
    boundaries.extend(match.end() for match in CLAUSE_BOUNDARY.finditer(text))
    boundaries.append(len(text))
    results = []
    for match in RATING_PATTERN.finditer(text):
        left = max(point for point in boundaries if point <= match.start())
        right = min(point for point in boundaries if point >= match.end())
        # A linked window catches constructions split by a comma ("не 7, а 8")
        # but clause text remains available for more precise cue weighting.
        window_left = max(0, left - 70)
        window_right = min(len(text), right + 70)
        results.append(
            {
                "value": int(match.lastgroup[1:]),
                "clause": text[left:right].strip(" ,"),
                "before": text[max(0, match.start() - 55) : match.start()],
                "after": text[match.end() : min(len(text), match.end() + 55)],
                "window": text[window_left:window_right],
            }
        )
    return results


def cue_count(patterns, text):
    return sum(bool(re.search(pattern, text)) for pattern in patterns)


def score_repair_evidence(mention):
    clause = mention["clause"]
    before = mention["before"]
    window = mention["window"]
    score = 0
    score += 4 * cue_count(
        (
            r"\b(вернее|точнее|правильнее|поправлюсь|исправляюсь)\b",
            r"\b(передумал\w*|изменил\w*\s+(?:ответ|оценк|решени))\b",
            r"\b(окончательн\w*|финальн\w*)\b",
            r"\b(нет|стоп),?\s*$",
        ),
        before,
    )
    score += 3 * cue_count(
        (
            r"\b(все[- ]?таки|итог\w*|в итоге)\b",
            r"\b(пусть будет|мой ответ|моя оценка|ставлю|выбираю|остановлюсь на)\b",
        ),
        clause,
    )
    score += 5 * cue_count(
        (
            r"\bне\s+(?:\w+\s+){0,2}(?:[0-9]|нол|один|два|три|четыр|пят|шест|сем|восем|девят|десят)\w*\s*,?\s*а\s*$",
            r"\b(?:было|будет)\s+не\s+\w+\s*,?\s*а\s*$",
        ),
        before,
    )
    # Explicit replacement language can live in the immediately linked clause.
    score += 2 * cue_count((r"\b(замен\w*|исправ\w*|а лучше)\b",), window)
    return score


def score_alternative_scope(mention):
    clause = mention["clause"]
    before = mention["before"]
    after = mention["after"]
    window = mention["window"]
    score = 0
    score += 4 * cue_count(
        (
            r"\b(если|если бы|кабы)\b",
            r"\b(поставил|поставила|дал|дала|оценил|оценила)\s+бы\b",
            r"\b(мог|могла|можно)\s+бы\b",
            r"\b(гипотетически|теоретически|условно)\b",
        ),
        clause,
    )
    score += 4 * cue_count(
        (
            r"\b(не|никак не)\s*$",
            r"\b(а не|но не|только не)\s*$",
            r"\b(не ставлю|не выбираю|не даю)\s*$",
        ),
        before,
    )
    score += 3 * cue_count(
        (
            r"^\s*(не подходит|не мой|не будет|не ставлю|не выбираю)",
            r"\b(отвергаю|исключаю|не вариант)\b",
        ),
        after,
    )
    score += 3 * cue_count(
        (
            r"\b(хотел\w*|думал\w*|сначала|раньше)\b",
            r"\b(вместо|в сравнении|по сравнению|чем)\b",
            r"\b(остаюсь|оставляю|все равно)\b",
        ),
        window,
    )
    score += 2 * cue_count((r"[\"«][^\"»]*$", r"^[^\"«]*[\"»]"), before + after)
    return score


def select_rating(messages):
    customer_messages = [message for message in messages if is_customer_role(message.get("role"))]
    customer_mentions = []
    for message in customer_messages:
        customer_mentions.extend(extract_rating_mentions(message.get("content", "")))

    selected_mention = customer_mentions[0]
    if len(customer_mentions) > 1:
        candidate = customer_mentions[-1]
        repair_score = score_repair_evidence(candidate)
        alternative_score = score_alternative_scope(candidate)
        if repair_score > alternative_score:
            selected_mention = customer_mentions[-1]
        else:
            selected_mention = customer_mentions[0]
    mention_index = customer_mentions.index(selected_mention) + 1
    return {"rating": selected_mention["value"], "mention": mention_index}


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        print(json.dumps(select_rating(request["messages"]), ensure_ascii=False))
