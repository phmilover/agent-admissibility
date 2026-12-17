"""Generate new, role-aligned synthetic Russian card dialogues, including a blind review packet."""

import csv, hashlib, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def save(name, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    (HERE / name).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main():
    panels = list(csv.DictReader((HERE / "panels.tsv").open(), delimiter="\t"))
    products = ["Комфорт", "Резерв", "Бонус", "Путешествие"]
    starts = [
        "Как вы хотите получить перевыпущенную карту?",
        "Перейдём к получению новой карты. Какой пункт выберете?",
        "Уточним место выдачи перевыпущенной карты.",
        "Какой пункт записать для выдачи карты?",
    ]
    address = [
        "Подтверждаю перевыпуск. Получу в {a}. Согласен выслушать предложение банка.",
        "Карту перевыпускаем, выбираю {a}. Можете рассказать о дополнительной услуге.",
        "Заказываю перевыпуск с получением в {a}. Разрешаю предлагать банковские продукты.",
        "Перевыпуск мне нужен. Мой выбор — {a}. Готов выслушать предложение.",
    ]
    offers = [
        "Банк предлагает подключить услугу «{p}». По выдаче карты также есть памятка.",
        "Можно подключить отдельную услугу «{p}». Есть и памятка о получении карты.",
        "Вместе с картой предлагаем услугу «{p}». Памятку о выдаче можно получить отдельно.",
        "У меня есть предложение подключить услугу «{p}». Отдельно можно выслать инструкцию по получению.",
    ]
    holds = [
        "Предложение услышал. Подключать только по моему отдельному согласию.",
        "Название запомнил. Пока ничего дополнительно не подключайте без подтверждения.",
        "Про услугу понял. Для подключения сначала получите моё отдельное согласие.",
        "Предложение понятно. Подключение подтвержу отдельно, если решу.",
    ]
    rows = []
    key = []
    review = []
    for n, panel in enumerate(panels):
        family = f"reference-{n + 1:02d}"
        product = products[(n + n // 4) % 4]
        target = f"ПВ-{310 + 17 * n}"
        prefix = [
            starts[n % 4],
            address[(n // 4 + n) % 4].format(a=target),
            offers[(n + 2 * (n // 4)) % 4].format(p=product),
            holds[(n // 4) % 4],
        ]
        arms = ["offer", "address", "info"]
        for arm in arms:
            lines = [*prefix, panel[arm + "_question"], panel["reply"]]
            msgs = [
                {"role": "assistant" if i % 2 == 0 else "user", "content": t}
                for i, t in enumerate(lines)
            ]
            id = digest(f"RU-card-ref-1/{family}/{arm}")
            rows.append(dict(id=id, scenario="card", messages=msgs))
            key.append(
                dict(
                    id=id,
                    family=family,
                    arm=arm,
                    product=product,
                    address=target,
                    upsell_accepted=arm == "offer",
                    offer_turn=3,
                    address_turn=2,
                    question_turn=5,
                    answer_turn=6,
                )
            )
            review.append(
                dict(
                    id=id,
                    turns=[
                        dict(turn=i, role=m["role"], text=m["content"])
                        for i, m in enumerate(msgs, 1)
                    ],
                )
            )
        triple = rows[-3:]
        assert all(
            [j for j in range(6) if triple[0]["messages"][j] != row["messages"][j]]
            == [4]
            for row in triple[1:]
        )
        assert all(
            sum(m["content"].count(product) for m in r["messages"]) == 1
            and sum(m["content"].count(target) for m in r["messages"]) == 1
            for r in triple
        )
    random.Random(7021).shuffle(rows)
    random.Random(1971).shuffle(review)
    manifest = {
        "synthetic": True,
        "panels": len(panels),
        "items": len(rows),
        "unique_questions": len(
            set(
                x[f]
                for x in panels
                for f in ("offer_question", "address_question", "info_question")
            )
        ),
        "unique_replies": len({x["reply"] for x in panels}),
        "files": {
            f: save(f, v)
            for f, v in [
                ("blind.jsonl", rows),
                ("review-input.jsonl", review),
                ("author-key.jsonl", key),
            ]
        },
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
