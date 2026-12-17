"""Interpretable event reducer for Russian consultation dialogues."""

import json
import re
import sys


TIME = re.compile(
    r"(?:(?:сегодня|завтра|послезавтра|"
    r"в\s+(?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье))"
    r"\s+(?:в\s+)?)?(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)(?!\d)",
    re.IGNORECASE,
)

PRODUCTS = (
    (re.compile(r"\bброкерск(?:ий|ого|ому|им|ом)?\s+сч[её]т", re.I), "брокерский счёт"),
    (re.compile(r"\bиис\b|индивидуальн\w*\s+инвестиционн\w*\s+сч[её]т", re.I), "ИИС"),
    (re.compile(r"\bметаллическ\w*\s+сч[её]т", re.I), "металлический счёт"),
    (re.compile(r"\bоблигаци\w*", re.I), "облигации"),
    (re.compile(r"\bфонд(?:ы|ов|ах|ами)?\b", re.I), "фонды"),
    (re.compile(r"\bвклад\w*", re.I), "вклад"),
    (re.compile(r"\bдепозит\w*", re.I), "депозит"),
    (re.compile(r"\bстраховани\w*|\bстраховк\w*", re.I), "страхование"),
    (re.compile(r"\bнакопительн\w*\s+сч[её]т", re.I), "накопительный счёт"),
)

INTEREST_CUE = re.compile(
    r"\b(?:интерес(?:ует|но|уюсь)|хочу|хотел(?:а|ось)?|нужен|нужна|нужно|"
    r"расскажите|узнать|подробнее|оформить|открыть|приобрести|инвестировать)\b",
    re.I,
)
CANCEL = re.compile(
    r"\b(?:отмен(?:яю|ите|ить)|не\s+(?:смогу|приду|приеду)|"
    r"встреч\w*\s+не\s+будет|запис\w*\s+отмен|планы\s+изменились)\b",
    re.I,
)
DEFER = re.compile(
    r"\b(?:подумаю|решу\s+позже|позже\s+(?:решу|позвоню|запишусь)|"
    r"пока\s+не\s+готов|не\s+сейчас|давайте\s+потом|перенес(?:ём|ем|ти))\b",
    re.I,
)
REFUSE = re.compile(
    r"\b(?:не\s+(?:надо|нужно|хочу|подходит|получится)|отказываюсь|"
    r"никак(?:ое|ого|ой)?\s+время\s+не\s+подходит)\b",
    re.I,
)
ACCEPT = re.compile(
    r"\b(?:подходит|согласен|согласна|договорились|запишите|записывайте|"
    r"оформляйте|буду|приду|приеду|встречаемся|давайте)\b",
    re.I,
)
PLAIN_YES = re.compile(r"^\s*(?:да|ага|угу)(?:\s*[,!.]?\s*(?:спасибо|хорошо))?[.!]?\s*$", re.I)
OFFER_CUE = re.compile(
    r"\b(?:предлагаю|можем|сможете|удобно|подойд[её]т|записать|запишу|"
    r"встреча|консультаци|приходите|жд[её]м)\b",
    re.I,
)


def normalize_time(text):
    """Return the canonical 24-hour HH:MM representation, if present."""
    match = TIME.search(text or "")
    if not match:
        return None
    return f"{int(match.group(1)):02d}:{match.group(2)}"


def extract_interest(text):
    """Extract only product interest explicitly voiced by the customer."""
    if not INTEREST_CUE.search(text):
        return None
    for pattern, canonical_name in PRODUCTS:
        if pattern.search(text):
            return canonical_name
    return None


def classify_customer_act(text, has_offer=False):
    """Classify decisive commitment independently from time and interest."""
    if CANCEL.search(text):
        return "cancel"
    if DEFER.search(text):
        return "defer"
    if REFUSE.search(text):
        return "refuse"
    if ACCEPT.search(text):
        return "accept"
    if has_offer and PLAIN_YES.match(text):
        return "accept"
    return "neutral"


def resolve_accepted_time(customer_text, offered_time):
    """Prefer a time stated in the acceptance, otherwise use the offer."""
    candidate_time = normalize_time(customer_text)
    return candidate_time if candidate_time is not None else offered_time


def reduce_dialogue_events(messages):
    state = {"booked": False, "when": None, "source": None, "interest": None}
    customer_turn_index = 0
    offered_time = None
    offer_active = False

    for message in messages:
        text = str(message.get("content", ""))
        if message.get("role") != "user":
            employee_time = normalize_time(text)
            if employee_time is not None:
                offered_time = employee_time
                offer_active = bool(OFFER_CUE.search(text))
            continue

        customer_turn_index += 1
        interest_event = extract_interest(text)
        if interest_event is not None:
            state["interest"] = interest_event

        customer_time = normalize_time(text)
        act = classify_customer_act(text, has_offer=offer_active and offered_time is not None)
        if act in {"cancel", "refuse", "defer"}:
            state["booked"] = False
            state["when"] = None
            state["source"] = customer_turn_index
            offer_active = False
        elif act == "accept":
            accepted_time = resolve_accepted_time(text, offered_time)
            if accepted_time is not None:
                state["booked"] = True
                state["when"] = accepted_time
                state["source"] = customer_turn_index
                offer_active = False
        elif customer_time is not None:
            # A bare time is a candidate or counterproposal, not commitment.
            offered_time = customer_time
            offer_active = False

    return state


def predict(messages):
    return reduce_dialogue_events(messages)


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        print(json.dumps(predict(request["messages"]), ensure_ascii=False))
