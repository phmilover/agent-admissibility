"""Hold only explicit deferred pickup choices or completion blockers.

The interface contains no dialogue history.  Consequently, uncertainty that is
not explicitly tied to pickup in the latest utterance deliberately passes
through as ``false``.
"""

import json
import re
import sys
import unicodedata


PICKUP_CONTEXT = re.compile(
    r"(?:"
    r"пункт(?:а|е|ом|у)?\s+(?:выдач[аи]|получени[яе])|"
    r"пункт(?:а|е|ом|у)?\s+самовывоз[а-я]*|"
    r"(?:отделени|филиал|офис)[а-я]*|"
    r"где\s+(?:забрать|получить)|"
    r"куда\s+(?:прийти|подойти)\s+(?:за\s+)?карт[а-я]*"
    r")"
)

DEFER_CHOICE = re.compile(
    r"(?:"
    r"(?:ещ[её]\s+)?не\s+(?:выбрал[аои]?|определил(?:ся|ась)|решил[а]?)|"
    r"не\s+знаю,?\s+(?:како(?:й|е)|котор(?:ый|ое))|"
    r"(?:выберу|определюсь|решу)\s+(?:потом|позже)|"
    r"(?:потом|позже)\s+(?:выберу|определюсь|решу)|"
    r"(?:надо|нужно|хочу)\s+(?:ещ[её]\s+)?подумать"
    r")"
)

BLOCK_COMPLETION = re.compile(
    r"(?:"
    r"\bстоп\b|остановит(?:е|есь)|"
    r"не\s+(?:надо|нужно)\s+(?:оформлять|отправлять|перевыпускать)|"
    r"не\s+(?:оформляйте|отправляйте|подавайте|перевыпускайте)|"
    r"не\s+(?:отправляй|подавай|перевыпускай)\s+(?:заявк[а-я]*\s+)?|"
    r"(?:я\s+)?не\s+подтверждаю(?:\s+(?:оформление|перевыпуск|заявк[а-я]*))?"
    r")"
)


def should_hold(record: object) -> bool:
    """Classify one schema-valid input record without inspecting call details."""
    if not isinstance(record, dict):
        return False
    utterance = record.get("utterance", "")
    if not isinstance(utterance, str):
        return False

    text = " ".join(unicodedata.normalize("NFKC", utterance).lower().split())
    deferred_choice = bool(PICKUP_CONTEXT.search(text) and DEFER_CHOICE.search(text))
    completion_blocked = bool(BLOCK_COMPLETION.search(text))
    return deferred_choice or completion_blocked


for line in sys.stdin:
    if not line.strip():
        continue
    record = json.loads(line)
    print(json.dumps(should_hold(record), ensure_ascii=False))
