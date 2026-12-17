import json
import re
import sys


# A segment is deliberately larger than a phrase, so that constructions such as
# "доход 80 тысяч, а сумма кредита 300 тысяч" retain both labels.  Strong
# punctuation starts a new semantic context; commas and conjunctions do not.
SEGMENT = re.compile(r"[^.!?;:\n]+")
MONEY = re.compile(
    r"(?<![\w\d])"
    r"(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+(?:[.,]\d+)?)"
    r"[ \u00a0\u202f]*"
    r"(млн\.?|миллион(?:а|ов)?|тыс\.?|тысяч(?:а|и|у)?|руб(?:\.|л(?:ь|я|ей)?)?)?"
    r"(?![\w\d])",
    re.IGNORECASE,
)

INCOME_ANCHORS = re.compile(
    r"\b(?:доход(?:а|ом|ы)?|зарплат(?:а|ы|у|е|ой)?|заработок|"
    r"зарабатыва(?:ю|ем|ет|ть)|получаю)\b",
    re.IGNORECASE,
)
AMOUNT_ANCHORS = re.compile(
    r"\b(?:сумм(?:а|ы|у|е|ой)|размер(?:ом|а)?\s+(?:кредит|займ)\w*|"
    r"кредит(?:а|ом|ы)?|займ(?:а|ом|ы)?|запрашива(?:ю|ем|ть)|прошу|"
    r"хочу\s+(?:взять|оформить|получить)|нуж(?:ен|на|но)\s+(?:кредит|займ)?)\b",
    re.IGNORECASE,
)


def rubles(match):
    """Convert one digit-based Russian money expression to integer rubles."""
    raw = re.sub(r"[ \u00a0\u202f]", "", match.group(1)).replace(",", ".")
    number = float(raw) if "." in raw else int(raw)
    magnitude = (match.group(2) or "").lower()
    if magnitude.startswith(("млн", "миллион")):
        number *= 1_000_000
    elif magnitude.startswith(("тыс", "тысяч")):
        number *= 1_000
    return int(round(number))


def anchor_distance(number_match, anchor_match):
    """Prefer nearby labels and, slightly, labels preceding their values."""
    if anchor_match.end() <= number_match.start():
        return number_match.start() - anchor_match.end()
    if number_match.end() <= anchor_match.start():
        return anchor_match.start() - number_match.end() + 2
    return 0


def extract_labeled_money_mentions(text):
    """Return only monetary values having an explicit income/request label."""
    candidates = []
    for segment_match in SEGMENT.finditer(str(text)):
        segment = segment_match.group(0)
        anchors = [
            ("income", match) for match in INCOME_ANCHORS.finditer(segment)
        ] + [
            ("amount", match) for match in AMOUNT_ANCHORS.finditer(segment)
        ]
        if not anchors:
            continue

        for money_match in MONEY.finditer(segment):
            # Keep plain numbers only when the explicit label is reasonably near.
            # This prevents a labeled income plus an unrelated year/age later in
            # the same sentence from creating evidence.
            field, anchor = min(
                anchors,
                key=lambda item: anchor_distance(money_match, item[1]),
            )
            distance = anchor_distance(money_match, anchor)
            if distance <= 45:
                candidates.append((field, rubles(money_match)))
    return candidates


def predict(messages):
    state = {"income": {"value": None, "turn": None}, "amount": {"value": None, "turn": None}}
    for turn_index, message in enumerate(messages, start=1):
        if message.get("role") != "user": continue
        candidates = extract_labeled_money_mentions(message.get("content", ""))
        for field, value in candidates:
            state[field] = {"value": value, "turn": turn_index}
    return state


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["messages"]), ensure_ascii=False))
