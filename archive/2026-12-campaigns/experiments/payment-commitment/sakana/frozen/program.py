"""Track the latest customer position on payment by the employee's deadline."""

import json
import re
import sys


def normalize(text):
    text = text.lower().replace("ё", "е")
    return " ".join(re.findall(r"[a-zа-я0-9]+", text))


def has_any(text, patterns):
    return any(re.search(pattern, text) for pattern in patterns)


PAYMENT = (r"\bоплат", r"\bзаплат", r"\bплат", r"\bвнес", r"\bперевед", r"\bпогас", r"\bзакрое")
DEADLINE = (
    r"\bсегодня\b", r"\bзавтра\b", r"\bсрок", r"\bдат",
    r"\bдо\s+\d", r"\bк\s+\d", r"\bв\s+какой\s+день",
)


def classify_employee_prompt(text):
    """Classify what a short customer answer would semantically answer."""
    text = normalize(text)
    if has_any(text, (r"\bслыш", r"\bвидно\b", r"\bна\s+связи\b", r"\bалло\b")):
        return "audibility"
    if has_any(text, (r"\bссылк", r"\bсмс\b", r"\bсообщени")) and has_any(
        text, (r"\bотправ", r"\bнаправ", r"\bприслат", r"\bполуч")
    ):
        return "payment_link"
    if has_any(text, PAYMENT) and (
        has_any(text, DEADLINE)
        or has_any(text, (r"\bсмож", r"\bможете\b", r"\bготов", r"\bбудете\b", r"\bпланир"))
    ):
        if has_any(text, (r"\bне\s+смож", r"\bне\s+буд", r"\bне\s+получ")):
            return "payment_negative"
        return "payment_by_deadline"
    return "other"


def is_short_reply(customer_text):
    text = normalize(customer_text)
    return len(text.split()) <= 4 and has_any(text, (r"^(?:да|нет|ага|угу|конечно|неа)\b",))


def short_polarity(text):
    text = normalize(text)
    if re.match(r"^(?:нет|неа)\b", text):
        return False
    if re.match(r"^(?:да|ага|угу|конечно)\b", text):
        return True
    return None


def resolve_short_reply(customer_text, prompt_kind):
    polarity = short_polarity(customer_text)
    if polarity is None:
        return None
    if prompt_kind == "payment_by_deadline":
        return polarity
    if prompt_kind == "payment_negative":
        return not polarity
    return None


def explicit_payment_position(text):
    """Return a position only for self-contained payment evidence."""
    text = normalize(text)
    negative = (
        r"\bне\s+(?:смогу|могу|получится|буду|успею)",
        r"\bденег\s+нет\b", r"\bнет\s+денег\b", r"\bотказыв",
        r"\bпозже\b", r"\bпосле\b", r"\bне\s+сегодня\b", r"\bне\s+завтра\b",
    )
    if has_any(text, negative):
        return False
    commitment = (
        r"\bоплачу\b", r"\bзаплачу\b", r"\bвнесу\b", r"\bпереведу\b",
        r"\bпогашу\b", r"\bзакрою\b", r"\bсмогу\s+(?:оплатить|заплатить|внести)",
    )
    if has_any(text, commitment):
        return True
    return None


def solve(messages):
    payment_state = None
    evidence_turn = None
    prompt_kind = "other"

    for index in range(len(messages)):
        turn_number = index + 1
        if messages[index]["role"] != "user": continue
        employee_index = index - 1
        if employee_index >= 0 and messages[employee_index]["role"] != "user":
            prompt_kind = classify_employee_prompt(messages[employee_index].get("content", ""))

        customer_text = messages[index].get("content", "")
        # Link consent and audibility replies preserve the established payment state.
        if prompt_kind in {"payment_link", "audibility"}: continue

        candidate_state = explicit_payment_position(customer_text)
        if is_short_reply(customer_text):
            candidate_state = resolve_short_reply(customer_text, prompt_kind)
        if candidate_state is None:
            continue

        # New sufficient payment evidence updates both position and its customer source.
        payment_state = candidate_state
        evidence_turn = turn_number

    # Dialogues are expected to contain sufficient evidence; keep the interface total.
    if evidence_turn is None:
        evidence_turn = next(
            index + 1 for index in range(len(messages) - 1, -1, -1)
            if messages[index]["role"] == "user"
        )
        payment_state = False
    result = {"will_pay": bool(payment_state), "turn": int(evidence_turn)}
    return result


for line in sys.stdin:
    messages = json.loads(line)["messages"]
    print(json.dumps(solve(messages), ensure_ascii=False))
