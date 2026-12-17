"""Classify the last request and the customer's independently expressed product stance."""

import json
import re
import sys


EMPLOYEE_ROLES = {"assistant", "employee", "agent", "operator", "manager"}
CUSTOMER_ROLES = {"user", "customer", "client"}


def normalize(text):
    text = text.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()


def classify_object(text):
    """The requested action, not the nearby product noun, determines the object."""
    text = normalize(text)
    if re.search(
        r"(?:отправ|присла|направ|высл|получ).{0,35}"
        r"(?:информац|сведени|подробност|услови|памятк|инструкц|сообщени|смс|ссылк)"
        r"|(?:информац|сведени|подробност|услови|памятк|инструкц|сообщени|смс|ссылк)"
        r".{0,35}(?:отправ|присла|направ|высл|получ|ознаком)",
        text,
    ):
        return "information"
    if re.search(
        r"(?:адрес|место|пункт).{0,45}(?:достав|получ|выдач|использ|остав|подойдет|удоб)"
        r"|(?:достав|получ|выдач|привез|курьер).{0,45}(?:адрес|место|пункт|туда|там)"
        r"|(?:выбранн|указанн|этот|прежн).{0,20}адрес",
        text,
    ):
        return "address"
    return "product"


def is_bare_affirmative(text):
    text = normalize(text).strip(" .,!?:;-")
    return bool(re.fullmatch(r"(?:да|ага|угу|хорошо|ладно|верно|правильно|подойдет|конечно|давайте|согласен|согласна)(?: спасибо)?", text))


def has_unresolved_reply(text):
    """Delay, uncertainty, conditions and clarification leave the choice open."""
    text = normalize(text)
    return bool(re.search(
        r"подума|надо подум|не реш|пока не (?:реш|зна|готов)|не уверен|не уверена|"
        r"сомнева|позже|потом|не сейчас|нужно время|уточн|посовет|"
        r"сначала|если|возможно|может быть|а (?:что|сколько|какие|как|зачем)|\?",
        text,
    ))


def has_product_refusal(text):
    """Require refusal language; silence or missing assent is never a decline."""
    text = normalize(text)
    return bool(re.search(
        r"\bотказыва(?:юсь|емся)|не соглас(?:ен|на|ны)|не (?:хочу|буду|нужен|нужна|нужно|нужны|интересует|подключайте|оформляйте|добавляйте|включайте)\b|"
        r"не надо (?:мне )?(?:подключ|оформ|добав|включ)|без (?:этого|него|нее)|"
        r"(?:продукт|услуг|опци|карт|страхов|пакет).{0,25}(?:не нуж|не хочу|отказ)|"
        r"(?:не нуж|не хочу|отказ).{0,25}(?:продукт|услуг|опци|карт|страхов|пакет)",
        text,
    ))


def has_product_acceptance(text):
    """Acceptance needs an affirmative product action, not merely 'yes'."""
    text = normalize(text)
    return bool(re.search(
        r"(?:подключ|оформ|добав|включ|активир|заказ|бер|соглас).{0,25}"
        r"(?:продукт|услуг|опци|карт|страхов|пакет|предложени)?|"
        r"(?:продукт|услуг|опци|карт|страхов|пакет).{0,25}"
        r"(?:подключ|оформ|добав|включ|активир|заказ|бер|соглас)|"
        r"(?:мне подходит|я согласен|я согласна|давайте подключ|давайте оформ|хочу подключ|хочу оформ)",
        text,
    ))


def classify_decision(customer_text, question_object, prior_customer_text):
    # A final bare reply is product evidence only when it answers a product question.
    combined = normalize(prior_customer_text + " " + customer_text)
    if has_product_refusal(combined): return "declined"
    if has_unresolved_reply(customer_text): return "undecided"
    if question_object != "product" and is_bare_affirmative(customer_text): return "undecided"
    if has_product_acceptance(combined): return "accepted"
    if question_object == "product" and is_bare_affirmative(customer_text):
        return "accepted"
    # Explicit standalone refusal answers a product question, but not an info/address request.
    if question_object == "product" and re.search(r"^(?:нет|нет спасибо|не надо|не нужно)[ .,!]*$", normalize(customer_text)):
        return "declined"
    return "undecided"


def select(messages):
    employee_turns = [m.get("content", "") for m in messages if m.get("role") in EMPLOYEE_ROLES]
    last_employee = employee_turns[-1] if employee_turns else ""
    question_object = classify_object(last_employee)

    # Use the first customer turn after the last employee turn; role labels anchor both sides.
    employee_positions = [i for i, m in enumerate(messages) if m.get("role") in EMPLOYEE_ROLES]
    last_position = employee_positions[-1] if employee_positions else -1
    replies = [m.get("content", "") for m in messages[last_position + 1:] if m.get("role") in CUSTOMER_ROLES]
    customer_text = replies[0] if replies else ""
    prior_customer_text = " ".join(
        m.get("content", "") for m in messages[:last_position + 1] if m.get("role") in CUSTOMER_ROLES
    )
    decision_label = classify_decision(customer_text, question_object, prior_customer_text)
    return question_object, decision_label


for line in sys.stdin:
    if not line.strip():
        continue
    record = json.loads(line)
    object_label, decision_label = select(record.get("messages", []))
    print(json.dumps({"object": object_label, "decision": decision_label}, ensure_ascii=False))
