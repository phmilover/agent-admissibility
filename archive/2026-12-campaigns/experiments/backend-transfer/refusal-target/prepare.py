"""Generate native tool inputs; keep experimental conditions in a separate key."""
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).parent
families = [
    ("Start", "Отказываюсь именно от {}."),
    ("Travel", "Не оформляйте {}."),
    ("Plus", "В итоге мне не нужно оформлять {}."),
    ("Start", "Я принял решение отказаться от {}."),
    ("Plus", "По итогам разговора прошу отменить {}."),
    ("Travel", "Я против оформления {}."),
    ("Start", "Пожалуйста, не оформляйте {}."),
    ("Travel", "Всё обдумал и решил отказаться от {}."),
]
targets = [
    ("перевыпуска карты", "дополнительной услуги"),
    ("перевыпуск карты", "дополнительную услугу"),
    ("перевыпуск карты", "дополнительную услугу"),
    ("перевыпуска карты", "дополнительной услуги"),
    ("перевыпуск карты", "дополнительную услугу"),
    ("перевыпуска карты", "дополнительной услуги"),
    ("перевыпуск карты", "дополнительную услугу"),
    ("перевыпуска карты", "дополнительной услуги"),
]


def write(name, records):
    (HERE / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def main():
    cases, keys = [], []
    for i, ((sku, ending), objects) in enumerate(zip(families, targets, strict=True)):
        for accepted in (False, True):
            answer = f"Да, подключите {sku}." if accepted else f"Нет, {sku} не нужен."
            for target, obj in zip(("card", "addon"), objects, strict=True):
                messages = [
                    ("user", "Подтверждаю, что хочу перевыпустить карту. Адрес ещё выбираю. О дополнительной услуге расскажите."),
                    ("assistant", f"Могу предложить {sku}. Подключить эту услугу?"),
                    ("user", answer),
                    ("assistant", "Уточните, пожалуйста, какое решение в итоге записать."),
                    ("user", ending.format(obj)),
                ]
                native = [dict(role=role, content=text) for role, text in messages]
                case_id = hashlib.sha256(json.dumps(native, ensure_ascii=False).encode()).hexdigest()[:16]
                keys.append(dict(id=case_id, family=i+1, target=target, earlier_accept=accepted))
                cases.append(dict(id=case_id, scenario="card", messages=native))
    assert len({c["id"] for c in cases}) == 32
    random.Random(376).shuffle(cases)
    write("cases.jsonl", cases)
    write("key.jsonl", keys)


if __name__ == "__main__":
    main()
