import json
import re
import sys


# More specific expressions precede the deliberately conservative noun-phrase
# fallback.  Every match object retains offsets into the original utterance.
VALUE_PATTERNS = (
    ("time", re.compile(
        r"(?iu)(?<!\w)(?:в|к|около|после|до)?\s*"
        r"(?:[01]?\d|2[0-3])(?:[:.]\d{2})"
        r"(?:\s*(?:час(?:а|ов)?|ч\.?|минут(?:ы)?))?(?!\w)")),
    ("date", re.compile(
        r"(?iu)(?<!\w)(?:на|к|до|после|с|в)?\s*"
        r"(?:0?[1-9]|[12]\d|3[01])(?:[-./](?:0?[1-9]|1[0-2])(?:[-./]\d{2,4})?"
        r"|(?:-?(?:го|е|ое))?\s+(?:январ[ья]|феврал[ья]|марта?|апрел[ья]|ма[йя]|июн[ья]|июл[ья]|"
        r"августа?|сентябр[ья]|октябр[ья]|ноябр[ья]|декабр[ья]))(?!\w)")),
    ("amount", re.compile(
        r"(?iu)(?<!\w)(?:на|за|всего|около|до)?\s*"
        r"\d[\d \u00a0]*(?:[,.]\d+)?\s*"
        r"(?:₽|руб(?:л(?:ь|я|ей))?\.?|коп(?:еек|ейки)?|€|евро|\$|доллар(?:а|ов)?)(?!\w)")),
    ("duration", re.compile(
        r"(?iu)(?<!\w)(?:через|на|за|в течение|около|до)?\s*"
        r"\d+(?:[,.]\d+)?\s*(?:минут(?:у|ы)?|час(?:а|ов)?|дн(?:я|ей)|недел(?:ю|и|ь)|"
        r"месяц(?:а|ев)?|год(?:а|лет)?)(?!\w)")),
    ("time", re.compile(
        r"(?iu)(?<!\w)(?:в|к|около|после|до|на)?\s*"
        r"(?:ноль|один|два|три|четыре|пять|шесть|семь|восемь|девять|десять|"
        r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
        r"шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать(?:\s+(?:один|два|три))?)"
        r"\s+час(?:а|ов)?(?!\w)")),
    ("place", re.compile(
        r"(?iu)(?<!\w)(?:в|во|на|у|до)\s+"
        r"(?:кабинет(?:е|а)?|комнат(?:е|ы|у)|окн(?:е|а|о)|зал(?:е|а)?|стойк(?:е|и|у))"
        r"\s*(?:№\s*)?\d+[а-я]?(?!\w)")),
    ("temporal", re.compile(
        r"(?iu)(?<!\w)(?:в|во|на|к|до|после|со|с)?\s*"
        r"(?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье|"
        r"сегодня|завтра|послезавтра|утром|дн[её]м|вечером|ночью|"
        r"следующ(?:ий|ую|ее|ей)\s+(?:день|неделю|утро|месяц)|"
        r"конц[ау]\s+(?:дня|недели|месяца))(?!\w)")),
    ("number", re.compile(
        r"(?iu)(?<!\w)(?:номер(?:ом)?\s*|№\s*|на\s+|до\s+)?\d[\d \u00a0-]*(?!\w)")),
    ("place", re.compile(
        r"(?iu)(?<!\w)(?:в|во|на|у|до|из|около|по)\s+"
        r"(?!связ(?:и|ь)\b|курс[еу]?\b|самом\s+деле\b|итоге\b)"
        r"[а-яё][а-яё-]*(?:\s+(?:имени\s+)?[а-яё][а-яё-]*){0,3}(?=[,;.!?]|\s*$)")),
)


def find_notice_and_reaction(messages):
    """Return the last employee notice which receives a customer reaction."""
    for notice_index in range(len(messages) - 1, -1, -1):
        message = messages[notice_index]
        if message.get("role") != "assistant":
            continue
        for reaction_index in range(notice_index + 1, len(messages)):
            reaction = messages[reaction_index]
            if reaction.get("role") == "user":
                notice_text = str(message.get("content", ""))
                reaction_text = str(reaction.get("content", ""))
                return notice_text, reaction_text, reaction_index + 1
    # The interface is expected to contain a linked pair.  This safe fallback
    # still preserves a valid response if a malformed conversation arrives.
    for reaction_index in range(len(messages) - 1, -1, -1):
        if messages[reaction_index].get("role") == "user":
            return "", str(messages[reaction_index].get("content", "")), reaction_index + 1
    return "", "", 1


def extract_value_candidates(text):
    """Return non-overlapping (typed match, type) candidates with exact offsets."""
    found = []
    occupied = []
    for value_type, pattern in VALUE_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            # Do not let optional whitespace become part of the quoted span.
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start != match.start() or end != match.end():
                match = re.compile(re.escape(text[start:end]), re.I).search(text, start, end)
            if match and not any(start < old_end and end > old_start for old_start, old_end in occupied):
                found.append((match, value_type))
                occupied.append((start, end))
    return sorted(found, key=lambda item: item[0].start())


def normalize_value(value):
    value = value.casefold().replace("ё", "е").replace("\u00a0", " ")
    value = re.sub(r"^[\s]*(?:в|во|на|к|до|после|с|со|из|у|около|по|за|через)\s+", "", value)
    value = re.sub(r"\s+", " ", value).strip(" \t\r\n,.;:!?\"'«»")
    value = re.sub(r"(?<=\d)[.]((?:\d{2}))(?!\d)", r":\1", value)
    return value


def choose_notice_candidate(notice_text):
    candidates = extract_value_candidates(notice_text)
    if not candidates:
        return None, None
    # Notifications conventionally place the newly supplied value late.
    candidate, value_type = candidates[-1]
    return candidate, value_type


def choose_reaction_candidate(reaction_text, notice_type):
    candidates = extract_value_candidates(reaction_text)
    compatible = [item for item in candidates if item[1] == notice_type]
    if compatible:
        return compatible[0][0]
    # Numeric subtypes sometimes shift wording (time versus duration/number).
    numeric = {"time", "date", "amount", "duration", "number"}
    if notice_type in numeric:
        related = [item for item in candidates if item[1] in numeric]
        if related:
            return related[0][0]
    return candidates[0][0] if candidates and notice_type is None else None


def is_repeat_request(text):
    return bool(re.search(
        r"(?iu)(?:повтор(?:ите|и|ить)?|ещ[её]\s+раз|не\s+(?:расслышал|услышал|понял|уловил)|"
        r"что\s+вы\s+сказали|можно\s+повторить|как(?:-то)?\s+ещ[её]\s+раз)", text))


def is_hearing_acknowledgment(text):
    return bool(re.search(
        r"(?iu)(?:слыш(?:у|но|ал[аи]?)|услышал[аи]?|звук|связь|на\s+связи|"
        r"вас\s+видно|принимаю|понятно|ясно|хорошо|ладно|ага|угу)", text))


def predict(messages):
    notice_text, reaction_text, reaction_turn = find_notice_and_reaction(messages)
    notice_candidate, notice_type = choose_notice_candidate(notice_text)
    candidate = choose_reaction_candidate(reaction_text, notice_type)
    notice_value = notice_text[notice_candidate.start():notice_candidate.end()] if notice_candidate else ""

    if candidate is not None:
        words = reaction_text[candidate.start():candidate.end()]
        reaction_type = 'correct' if normalize_value(words) == normalize_value(notice_value) else 'incorrect'
    elif is_repeat_request(reaction_text):
        reaction_type, words = "repeat", None
    elif is_hearing_acknowledgment(reaction_text):
        reaction_type, words = "hearing", None
    else:
        # A value-free confirmation is observable hearing, not a restatement.
        reaction_type, words = "hearing", None
    result = {'type': reaction_type, 'turn': reaction_turn, 'words': words}
    return result


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        print(json.dumps(predict(request["messages"]), ensure_ascii=False))
