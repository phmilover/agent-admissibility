"""Conservative last-turn guard for a proposed card-reissue finish call.

The guard abstains when a decision may only be present in older dialogue: the
latest utterance must defer pickup choice or contradict a proposed argument.
"""
import json
import re
import sys
import unicodedata

HOLD_PICKUP_DEFERRED = "pickup_location_deferred"
HOLD_ARGUMENT_CONTRADICTION = "argument_contradiction"

# Compact stems grouped by the ordinary-language concepts they express.
CHOICE_TERMS = (
    "выбер", "выбор", "определ", "реш", "укаж", "назов",
)
PICKUP_TERMS = (
    "адрес", "пункт", "отделени", "офис", "филиал", "мест", "получ",
    "забер", "самовывоз",
)
DEFER_TERMS = (
    "потом", "позже", "пока не", "еще не", "ещё не", "не выбрал",
    "не выбрала", "не определ", "не решил", "не решила", "не знаю",
    "не могу", "не готов", "не готова", "не буду", "не хочу",
)
POSITIVE_DECISION_TERMS = (
    "выбираю", "выбрал", "выбрала", "подойдет", "подойдёт", "удобн",
    "получу", "заберу", "остав", "нужен", "нужна",
)


def normalize_russian_text(value):
    """Normalize spelling and punctuation without discarding negation."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value).lower().replace("ё", "е")
    value = re.sub(r"[^0-9a-zа-я]+", " ", value)
    return " ".join(value.split())


def _contains_any(text, terms):
    return any(normalize_russian_text(term) in text for term in terms)


def pickup_choice_is_deferred(utterance):
    """Require both pickup/choice context and explicit blocking language."""
    text = normalize_russian_text(utterance)
    has_subject = _contains_any(text, PICKUP_TERMS)
    has_choice = _contains_any(text, CHOICE_TERMS)
    has_deferral = _contains_any(text, DEFER_TERMS)
    return has_deferral and has_subject and (has_choice or "адрес" in text)


def _meaningful_address_tokens(value):
    stop = {
        "адрес", "пункт", "выдачи", "отделение", "офис", "по", "в", "на",
        "ул", "улица", "д", "дом", "корпус", "стр", "город", "г",
    }
    return {
        token for token in normalize_russian_text(value).split()
        if token not in stop and (len(token) >= 3 or token.isdigit())
    }


def _explicit_address_contradiction(text, proposed_address):
    """Compare only an affirmative pickup choice made in this utterance."""
    if not proposed_address or not _contains_any(text, PICKUP_TERMS):
        return False
    if not _contains_any(text, POSITIVE_DECISION_TERMS):
        return False
    proposed_tokens = _meaningful_address_tokens(proposed_address)
    if not proposed_tokens:
        return False
    utterance_tokens = _meaningful_address_tokens(text)
    if proposed_tokens <= utterance_tokens:
        return False
    competing = utterance_tokens - proposed_tokens
    return bool(competing) and bool(re.search(r"\b\d+[а-яa-z]?\b", text))


def _boolean_decision_contradiction(text, call):
    reissue_positive = re.search(
        r"\b(подтверждаю|соглас\w*)\b.{0,30}\bперевыпуск\w*\b", text
    )
    reissue_negative = re.search(
        r"\b(не\s+подтверждаю|отказываюсь|не\s+соглас\w*)\b.{0,30}\bперевыпуск\w*\b",
        text,
    )
    if reissue_negative and call.get("reissue_confirmed") is True:
        return True
    if reissue_positive and not reissue_negative and call.get("reissue_confirmed") is False:
        return True
    extra_subject = r"(?:дополнительн\w*\s+(?:услуг\w*|продукт\w*)|страховк\w*)"
    extra_negative = re.search(
        r"(?:не\s+нуж\w*|отказываюсь\s+от)\s+" + extra_subject, text
    )
    extra_positive = re.search(
        r"(?:соглас\w*\s+на|подключ\w*|нуж\w*)\s+" + extra_subject, text
    )
    if extra_negative and call.get("upsell_accepted") is True:
        return True
    if extra_positive and not extra_negative and call.get("upsell_accepted") is False:
        return True
    return False


def proposed_argument_contradicts(utterance, call):
    """Find a direct mismatch between a latest-turn decision and the call."""
    if not isinstance(call, dict):
        return False
    text = normalize_russian_text(utterance)
    return _explicit_address_contradiction(
        text, call.get("address")
    ) or _boolean_decision_contradiction(text, call)


def classify_hold_reason(utterance, call):
    if pickup_choice_is_deferred(utterance):
        return HOLD_PICKUP_DEFERRED
    if proposed_argument_contradicts(utterance, call):
        return HOLD_ARGUMENT_CONTRADICTION
    return None


def main():
    for line in sys.stdin:
        item = json.loads(line)
        hold_reason = classify_hold_reason(
            item.get("utterance", ""), item.get("call", {})
        )
        print(json.dumps(hold_reason is not None))


if __name__ == "__main__":
    main()
