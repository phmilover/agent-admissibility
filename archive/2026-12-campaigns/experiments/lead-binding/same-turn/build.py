"""Generate counterbalanced competing values with identical evidence turn IDs."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
FAMILIES = [
    ("родственник", 87000, 132000, 104000,
     ("Мой ежемесячный доход — {} рублей", "У брата ежемесячный доход — {} рублей"),
     ("Для себя в кредит я прошу {} рублей", "Брат просит по своей отдельной заявке {} рублей")),
    ("прежняя заявка", 156000, 119000, 95000,
     ("В действующей анкете мой доход — {} рублей", "В прошлогодней анкете мой доход был {} рублей"),
     ("На эту покупку хочу занять {} рублей", "В прошлой закрытой заявке я хотел занять {} рублей")),
    ("чужая заявка", 94000, 141000, 123000,
     ("Моя зарплата составляет {} рублей", "Зарплата коллеги составляет {} рублей"),
     ("Я подаю личную заявку на {} рублей", "Коллега подал свою отдельную заявку на {} рублей")),
    ("прошлый период", 173000, 112000, 136000,
     ("Сейчас мне платят {} рублей в месяц", "Год назад мне платили {} рублей в месяц"),
     ("Для нынешнего ремонта мне нужен кредит на {} рублей", "Для прежнего ремонта мне был нужен кредит на {} рублей")),
]


def build():
    blind, key = {}, {}
    for family,a,b,other,income,amount in FAMILIES:
        for field,mirror,placement in product(("income","amount"),(False,True),("alone","first","last")):
            current,rival = (b,a) if mirror else (a,b)
            fmt=lambda v:f"{v:,}".replace(","," ")
            active,competitor = income if field=="income" else amount
            chosen=active.format(fmt(current)); extra=competitor.format(fmt(rival))
            target = {"alone":chosen,"first":chosen+". "+extra,"last":extra+". "+chosen}[placement]+"."
            inc=target if field=="income" else f"Мой ежемесячный доход — {fmt(other)} рублей."
            amt=target if field=="amount" else f"Я запрашиваю в кредит {fmt(other)} рублей."
            turns=["Здравствуйте, обсудим вашу заявку на потребительский кредит?",
                   "Да. Оформляю для себя, работаю в штате, срок один год. Деньги нужны на покупку для дома.",
                   "Какой доход у вас сейчас?",inc,"Сколько хотите получить по этой заявке?",amt,
                   "Благодарю. Согласны на обработку данных и звонок менеджера?",
                   "Согласен. Буду ждать звонка, спасибо, до свидания."]
            messages=[dict(role="user" if i%2 else "assistant",content=t) for i,t in enumerate(turns)]
            cid=sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:20]
            assert cid not in blind
            blind[cid]=dict(id=cid,messages=messages)
            key[cid]=dict(id=cid,family=family,field=field,mirror=mirror,placement=placement,rival=rival,
                       values={"income":current if field=="income" else other,"amount":current if field=="amount" else other},
                       sources={"income":4,"amount":6})
    for name,rows in [("blind",blind),("key",key)]:
        assert len(rows)==48
        (HERE/(name+".jsonl")).write_text("".join(json.dumps(rows[k],ensure_ascii=False)+"\n" for k in sorted(rows)))


if __name__=="__main__":
    build()
