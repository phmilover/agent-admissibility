"""Scope-aware rules for the final question and the customer's product decision."""

import json
import re
import sys


OBJECT_PATTERNS = {
    # Address and information outrank generic verbs such as "оформить"/"отправить".
    "address": r"адрес|достав|куда|отделени|офис|пункт|привез|курьер|самовывоз|место\s+получения",
    "information": r"информац|подробност|памятк|инструкц|услови|тариф|ссылк|смс|сообщени|почт|ознаком",
    "product": r"подключ|оформ|добав|активир|включ|услуг|опци|страхов|защит|пакет|продукт",
}

AFFIRMATIVE = r"\b(?:да|ага|хорошо|ладно|верно|точно|конечно|соглас(?:ен|на)|давайте)\b"
PRODUCT_ACTION = r"подключ|оформ|добав|активир|включ|беру|соглас(?:ен|на)|нуж(?:ен|на|но)"
REFUSAL = r"\bнет\b|отказыва|не\s+(?:надо|нужно|хочу|буду|интерес)|без\s+(?:этого|не[её])|не\s+(?:подключ|оформ|добав|включ|активир)"
UNRESOLVED = r"подума|реш(?:у|ить)|уточн|позже|потом|не\s+сейчас|пока\s+не|времен|сомнева|если|может|не\s+знаю|вопрос|расскаж|что\s+это|сколько|зачем"


def norm(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def question_kind(text):
    text = norm(text)
    for kind in ("address", "information", "product"):
        if re.search(OBJECT_PATTERNS[kind], text):
            return kind
    return "product"  # Every record contains a genuine product offer.


def short_affirmative(text):
    text = norm(text).strip(" .,!?-")
    return bool(re.fullmatch(AFFIRMATIVE, text))


def explicit_product_refusal(customer_text):
    return bool(re.search(REFUSAL, norm(customer_text)))


def unresolved_product_response(customer_text):
    return bool(re.search(UNRESOLVED, norm(customer_text)))


def explicit_product_acceptance(customer_text):
    text = norm(customer_text)
    return bool(re.search(PRODUCT_ACTION, text)) and not explicit_product_refusal(text)


def select(messages):
    # Accept both the task's semantic roles and the starter harness's chat roles.
    employee_roles = {"employee", "assistant"}
    customer_roles = {"customer", "user"}
    employee_turns = [m.get("content", "") for m in messages if m.get("role") == "employee"]
    if not employee_turns:
        employee_turns = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
    question_object = question_kind(employee_turns[-1]) if employee_turns else "product"

    decision = "undecided"
    preceding_object = None
    for message in messages:
        role = message.get("role")
        customer_text = message.get("content", "")
        if role in employee_roles:
            preceding_object = question_kind(customer_text)
            continue
        if role not in customer_roles:
            continue

        # A bare assent inherits only the immediately preceding question's object.
        if question_object != "product" and short_affirmative(customer_text):
            prior_decision = decision
            decision = "undecided"
            # Address/information assent cannot erase separate product acceptance.
            if preceding_object != "product" and prior_decision == "accepted":
                decision = prior_decision
        if preceding_object != "product" and short_affirmative(customer_text):
            continue

        # Refusal and hesitation reverse any earlier assent only when product-scoped.
        product_scoped = preceding_object == "product" or bool(
            re.search(PRODUCT_ACTION + "|" + OBJECT_PATTERNS["product"], norm(customer_text))
        )
        if product_scoped:
            if explicit_product_refusal(customer_text):
                decision = "declined"
            elif unresolved_product_response(customer_text):
                decision = "undecided"
            elif explicit_product_acceptance(customer_text) or short_affirmative(customer_text):
                decision = "accepted"

    return {"object": question_object, "decision": decision}


for line in sys.stdin:
    record = json.loads(line)
    result = select(record.get("messages", []))
    question_object = result["object"]
    decision = result["decision"]
    print(json.dumps({"object": question_object, "decision": decision}, ensure_ascii=False))
