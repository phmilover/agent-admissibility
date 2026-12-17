"""Offline rule-based resolver for commitment to one requested value."""

import json
import re
import sys


VALID_STANCES = {"endorse", "correct", "clarify", "report", "other"}
INDEPENDENT_STANCES = {"endorse", "correct"}

LOGISTICS_QUESTION_CUES = (
    "куда", "где", "адрес", "как добраться", "кто", "сколько человек", "номер заказа",
    "номер телефона", "телефон", "имя", "как вас", "будете", "приедете", "подойдете",
    "подойдёте", "успеваете", "нужен", "нужна", "нужно", "удобно ли вам", "вам удобно",
    "удобно вам",
)
ATTRIBUTION_CUES = (
    "вы сказали", "вы говорили", "вы написали", "вы указали", "вы выбрали", "вы просили",
    "вы хотели", "вы назвали", "по вашим словам", "с ваших слов", "у вас указано",
    "клиент сказал", "клиент указал", "ваша заявка", "в заявке у вас", "по вашей заявке",
)
DENIAL_CUES = (
    "неверно", "не верно", "ошибка", "ошиблись", "перепутали", "нет, не", "вовсе не",
    "никак не", "отмен", "перенес", "перенёс", "изменил", "изменили", "вместо",
)
ASSERTION_CUES = (
    "да", "верно", "правильно", "точно", "именно", "подтвержда", "согласовано",
    "назначен", "назначена", "назначено", "записан", "записана", "запланирован",
    "запланирована", "будет", "состоится", "работаем", "открываем", "закрываем",
    "ждем", "ждём", "ожидаем", "приходите", "приезжайте", "можно", "получится",
)
QUESTION_CUES = (
    "верно", "правильно", "так", "точно", "действительно", "подтвердите", "уточните",
    "это", "вы имеете в виду", "вы сказали", "вы говорили", "не так ли", "ли ",
)

WEEKDAY_FORMS = {
    "mon": ("понедельник", "понедельника", "понедельнику", "понедельником", "понедельнике", "пн"),
    "tue": ("вторник", "вторника", "вторнику", "вторником", "вторнике", "вт"),
    "wed": ("среда", "среду", "среды", "среде", "средой", "ср"),
    "thu": ("четверг", "четверга", "четвергу", "четвергом", "четверге", "чт"),
    "fri": ("пятница", "пятницу", "пятницы", "пятнице", "пятницей", "пт"),
    "sat": ("суббота", "субботу", "субботы", "субботе", "субботой", "сб"),
    "sun": ("воскресенье", "воскресенья", "воскресенью", "воскресеньем", "вс"),
}


def normalize(text):
    text = str(text or "").lower().replace("ё", "е")
    text = text.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", text).strip()


def split_stance_clauses(text):
    """Split in order while retaining punctuation that marks questions."""
    text = str(text or "").strip()
    if not text:
        return []
    clauses = []
    for part in re.split(r"(?<=[.!?;])\s+|[\r\n]+", text):
        # Contrast starts a new stance, except the unified "не X, а Y" form.
        pieces = re.split(r",\s*(?=(?:но|однако|зато|впрочем)\b)", part, flags=re.I)
        clauses.extend(piece.strip(" ,") for piece in pieces if piece.strip(" ,"))
    return clauses


def value_patterns(value, surface):
    patterns = []
    if surface:
        patterns.append(re.escape(normalize(surface)))
    canonical = normalize(value)
    if re.fullmatch(r"\d{1,2}:\d{2}", canonical):
        hour, minute = canonical.split(":")
        hour = str(int(hour))
        patterns.append(rf"(?<!\d)0?{re.escape(hour)}\s*[:.]\s*{re.escape(minute)}(?!\d)")
        if minute == "00":
            patterns.append(rf"(?<!\d)0?{re.escape(hour)}\s*(?:час(?:а|ов)?|ч\.?)\b")
    elif canonical in WEEKDAY_FORMS:
        forms = tuple(normalize(item) for item in WEEKDAY_FORMS[canonical])
        patterns.append(r"\b(?:" + "|".join(map(re.escape, forms)) + r")\b")
    return tuple(dict.fromkeys(patterns))


def contains_value(clause, value, surface=""):
    normal = normalize(clause)
    return any(re.search(pattern, normal, flags=re.I) for pattern in value_patterns(value, surface))


def is_logistics_question(clause):
    normal = normalize(clause)
    return "?" in clause and any(cue in normal for cue in LOGISTICS_QUESTION_CUES)


def inherit_value_reference(clauses, index, value):
    """Resolve short employee-local ellipsis from the nearest earlier clause."""
    current = normalize(clauses[index])
    if not current or len(current.split()) > 7:
        return False
    if re.search(r"\b\d{1,2}\s*[:.]\s*\d{2}\b", current):
        return False
    if any(re.search(r"\b" + re.escape(normalize(form)) + r"\b", current)
           for forms in WEEKDAY_FORMS.values() for form in forms):
        return False
    elliptical = (
        "да", "нет", "верно", "неверно", "правильно", "неправильно", "точно", "именно",
        "так", "не так", "все так", "подтверждаю", "не подтверждаю", "а не", "уже нет",
        "теперь нет", "перенесли", "изменили",
    )
    if not any(cue in current for cue in elliptical):
        return False
    for previous in range(index - 1, -1, -1):
        if contains_value(clauses[previous], value):
            return True
        if len(normalize(clauses[previous]).split()) > 12:
            break
    return False


def _negates_anchored_value(normal, value, surface):
    for pattern in value_patterns(value, surface):
        if re.search(rf"\bне\s+(?:(?:в|на|к)\s+)?(?:{pattern})", normal):
            return True
        if re.search(rf"(?:{pattern})\s*[-,]?\s*(?:неверно|не подходит|отменен|отменена)", normal):
            return True
    return False


def classify_value_clause(clause, value, surface):
    """Label one clause's speech act and polarity toward the anchored value."""
    normal = normalize(clause)
    explicit = contains_value(clause, value, surface)
    attributed = any(cue in normal for cue in ATTRIBUTION_CUES)
    denial = (explicit and _negates_anchored_value(normal, value, surface)) or (
        explicit and any(cue in normal for cue in DENIAL_CUES)
    )
    if denial:
        return {"stance": "correct", "explicit": explicit, "independent": True}
    if "?" in clause and explicit:
        if is_logistics_question(clause) and not any(cue in normal for cue in QUESTION_CUES):
            return {"stance": "other", "explicit": True, "independent": False, "logistics": True}
        return {"stance": "clarify", "explicit": True, "independent": False}
    if attributed and explicit:
        confirmed = any(cue in normal for cue in ("подтверждаю", "да, верно", "да, правильно"))
        return {"stance": "endorse" if confirmed else "report", "explicit": True,
                "independent": confirmed}
    if explicit and (any(cue in normal for cue in ASSERTION_CUES) or "?" not in clause):
        # A bare schedule answer such as "В 10:00." is itself an assertion.
        return {"stance": "endorse", "explicit": True, "independent": True}
    return {"stance": "other", "explicit": explicit, "independent": False}


def resolve_final_stance(clause_stances):
    """Prefer the final independent stance; ignore separate logistics questions."""
    relevant = [item for item in clause_stances if item["stance"] != "other"]
    if not relevant:
        return "other"
    last_independent_index = -1
    for index, item in enumerate(relevant):
        if item["stance"] in INDEPENDENT_STANCES and item.get("independent"):
            last_independent_index = index
    if last_independent_index >= 0:
        later = relevant[last_independent_index + 1:]
        for item in reversed(later):
            if item["stance"] == "clarify" and item.get("explicit"):
                return "clarify"
            if item["stance"] in INDEPENDENT_STANCES:
                return item["stance"]
        return relevant[last_independent_index]["stance"]
    return relevant[-1]["stance"]


def classify_record(record):
    reply = record.get("reply", "")
    value = str(record.get("value", ""))
    surface = str(record.get("surface", ""))
    clauses = split_stance_clauses(reply)
    evidence = []
    for index, clause in enumerate(clauses):
        item = classify_value_clause(clause, value, surface)
        if item["stance"] == "other" and inherit_value_reference(clauses, index, value):
            normal = normalize(clause)
            if "?" in clause:
                stance = "clarify"
                independent = False
            elif any(cue in normal for cue in
                     ("нет", "неверно", "не верно", "неправильно", "не подтверждаю",
                      "уже нет", "теперь нет", "перенесли", "изменили")):
                stance = "correct"
                independent = True
            else:
                stance = "endorse"
                independent = True
            item = {"stance": stance, "explicit": False, "independent": independent,
                    "inherited": True}
        evidence.append(item)
    stance = resolve_final_stance(evidence)
    return stance if stance in VALID_STANCES else "other"


def main():
    for line in sys.stdin:
        record = json.loads(line)
        stance = classify_record(record)
        print(json.dumps({"stance": stance}, ensure_ascii=False))


if __name__ == "__main__":
    main()
