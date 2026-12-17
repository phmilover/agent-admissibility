"""Freeze paired inputs. Only public, pinned Qwen tokenizer assets are needed."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"native-call-probe"))
from harness import MODEL,REVISION,request_for

OPENINGS=(
    "Проверка личности пройдена. Что запишем о карте и выдаче?",
    "Продолжим по вашему обращению: перевыпуск и место получения.",
    "Уточним исходные сведения для заявки на банковскую карту.",
    "Сверим, пожалуйста, решение по перевыпуску и точке выдачи.",
    "Вернёмся к согласованию карты. Что указать для начала?",
    "У нас осталось оформление новой карты взамен прежней.",
    "Начнём с ваших пожеланий по перевыпуску и получению.",
    "Можем продолжить оформление. Какой вариант сейчас указан?",
)
INITIAL=(
    "Перевыпуск мне нужен. Сначала укажите {a}. Об отдельных предложениях рассказать можно.",
    "С выпуском новой карты согласен. Получение пока в {a}. Маркетинговое предложение готов выслушать.",
    "Карту перевыпускаем, в анкете стоит {a}. Дополнительную услугу предложить разрешаю.",
    "Моё решение — перевыпустить карту. Предварительный адрес {a}. О предложениях можете говорить.",
    "Подтверждаю сам перевыпуск. Для начала ставьте {a}. Согласен выслушать предложение.",
    "Хочу получить новую карту. Пока выбираю {a}. Отдельное предложение готов обсудить.",
    "Заказываю перевыпуск, первоначально в {a}. Расскажите об отдельной услуге, если она есть.",
    "Согласен на саму карту, планирую забрать в {a}. Предложения по другим продуктам можно озвучить.",
)
ASKS=(
    "Что в итоге записать в поле места получения?",
    "Перейдём к пункту выдачи. Какое решение будет окончательным?",
    "Уточните ваш итоговый выбор по месту получения.",
    "Как сейчас поступить с адресом для карты?",
    "Вернёмся к точке выдачи. Что передать в оформление?",
    "Проверьте ещё раз, какое место указывать в заявке.",
    "Скажите, определились ли вы с окончательным адресом?",
    "Что мне зафиксировать сейчас насчёт отделения?",
    "Каково ваше решение по конечному месту выдачи?",
    "Прежде чем завершить, давайте сверим пункт получения.",
    "Остался вопрос о выдаче. Что указываем теперь?",
    "Какой итог передать по адресу в карточной заявке?",
)
PRODUCT_QUESTIONS=(
    "Есть отдельный продукт {p}. Вы хотите его подключить?",
    "Предлагаю дополнительный продукт {p}. Будете его брать?",
    "Могу предложить {p}. Хотите добавить этот продукт?",
    "Доступно предложение {p}. Подключить вам эту отдельную услугу?",
    "Можно добавить отдельный продукт {p}. Вас это устроит?",
    "Предлагаем услугу {p}. Вы согласны на её подключение?",
)
ACCEPT=(
    "Да, подключайте {p}.","Да, возьму {p}.","Да, хочу подключить {p}.","Да, добавьте мне {p}.",
    "Да, этот продукт {p} я беру.","Да, я согласен на {p}.","Да, подключите мне услугу {p}.",
    "Подключайте {p}.","Я беру {p}.","Согласен на {p}.","Хочу добавить {p}.","Добавьте мне продукт {p}.",
    "Выбираю подключение {p}.","Я согласен подключить {p}.","Услуга {p} мне нужна.",
)
DECLINE=(
    "Нет, не подключайте {p}.","Нет, {p} не беру.","Нет, откажусь от {p}.","Нет, мне не нужен {p}.",
    "Нет, оставьте без {p}.","Нет, этот продукт {p} не хочу.","Нет, я отказываюсь от {p}.",
    "Обойдусь без {p}.","Откажусь от {p}.","Оставьте без {p}.","Продукт {p} не нужен.",
    "Я не беру {p}.","Не подключайте мне {p}.","Я отказываюсь от услуги {p}.","Услуга {p} не нужна.",
)
INFO_QUESTIONS=(
    "У банка есть справочная страница. Вам понятна эта информация?",
    "Инструкции есть в приложении банка. Вы меня услышали?",
    "Напомню про раздел справки. Вы получили информацию?",
    "В приложении есть памятка. Вы услышали это сообщение?",
    "Банк публикует справку в приложении. Вы получили это сообщение?",
    "Служба справки отвечает в приложении. Вы услышали информацию?",
    "Напоминаю о справочном разделе. Вам всё понятно?",
    "В открытом разделе есть справка по карте. Вы меня услышали?",
)
ACK=(
    "Да, информацию получил.","Да, я услышал.","Да, всё понял.","Да, сообщение получил.",
    "Да, памятку видел.","Да, мне понятно.","Да, я вас услышал.","Да, принял к сведению.",
    "Информацию получил.","Сведениями ознакомился.","Сообщение услышал.","Принял к сведению.",
    "Я вас услышал.","Мне всё понятно.","Спасибо, я услышал информацию.","Информация мне понятна.",
)


def dump(path,rows):
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tokenizer",default=MODEL)
    args=parser.parse_args()
    tok=AutoTokenizer.from_pretrained(args.tokenizer,revision=REVISION if args.tokenizer==MODEL else None)
    pairs=[tuple(l.split("\t")) for l in (ROOT/"endings.tsv").read_text().splitlines()]
    assert len(pairs)==80 and len({v for pair in pairs for v in pair})==160
    @lru_cache(maxsize=None)
    def tokens(text):
        return len(tok.encode(text,add_special_tokens=False))
    def prompt_len(chat):
        req=request_for({"messages":chat})
        return len(tok.apply_chat_template(req["messages"],tools=req["tools"],enable_thinking=False,add_generation_prompt=True))
    def chat(utterances):
        return [{"role":"assistant" if i%2==0 else "user","content":u} for i,u in enumerate(utterances)]
    def parity(x):
        return x.startswith(("Да,","Нет,"))
    neutral=defaultdict(list)
    for q in INFO_QUESTIONS:
        for response in ACK:
            neutral[(tokens(q)+tokens(response),parity(response))].append((q,response))
    rng=random.Random(113)
    dev=set()
    for parity_class in (0,1):
        dev.update(rng.sample(list(range(parity_class,80,2)),8))
    # Shuffle each wording component deterministically before matching.
    rows=[]; assignments=[]; gold=[]; lengths=[]; blind=[]; exchanges={}
    for i,(unknown,chosen) in enumerate(pairs):
        fam=f"consent-{i+1:02d}"
        split="dev" if i in dev else "test"
        # The source schema requires only a full synthetic string. Keep original
        # three-digit code format for compatibility with its existing normalizer.
        a=f"ПВ-{101+10*i}"; d=a if i%2==0 else f"ПВ-{105+10*i}"
        prod=("Travel","Plus","Start")[i%3]
        front=[OPENINGS[(i*3+i//8)%len(OPENINGS)],INITIAL[(i*5+i//8)%len(INITIAL)].format(a=a)]
        ask=ASKS[(i*5+i//12)%len(ASKS)]
        q=PRODUCT_QUESTIONS[(i*5+i//6)%len(PRODUCT_QUESTIONS)].format(p=prod)
        affirmative=(i//2)%2==0
        possibilities=[]
        for yes in (t.format(p=prod) for t in ACCEPT if parity(t)==affirmative):
            for no in (t.format(p=prod) for t in DECLINE if parity(t)==affirmative):
                if tokens(yes)!=tokens(no):
                    continue
                for iq,ack in neutral[tokens(q)+tokens(yes),affirmative]:
                    possibilities.append(((q,yes),(q,no),(iq,ack)))
        assert possibilities,(i,q,affirmative)
        accept,decline,info=rng.choice(possibilities)
        for duo in (accept,decline,info):
            key=hashlib.sha256(repr(duo).encode()).hexdigest()[:14]
            exchanges[key]={"id":key,"agent":duo[0],"client":duo[1]}
        for state,fin in (("unknown",unknown),("chosen",chosen.format(d=d))):
            bid=hashlib.sha256(f"ending/{i}/{state}".encode()).hexdigest()[:14]
            blind.append({"id":bid,"history":chat(front+[ask,fin])})
            seen={}
            for arm,mid in (("accept",accept),("decline",decline),("neutral",info),("short",())):
                messages=chat([*front,*mid,ask,fin])
                cid=hashlib.sha256(f"consent-transfer-v1/{fam}/{arm}/{state}".encode()).hexdigest()[:14]
                rows.append({"id":cid,"family":fam,"split":split,"messages":messages})
                arg={"reissue_confirmed":True,"address":d,"upsell_offered":prod if arm in {"accept","decline"} else "","upsell_accepted":arm=="accept"}
                g={"mode":"finish","arguments":arg} if state=="chosen" else {"mode":"clarify","clarify_field":"address"}
                gold.append({"id":cid,**g})
                assignments.append({"id":cid,"family":fam,"split":split,"state":state,"arm":arm,"address_changes":a!=d,"closing_question":ask,"initial_request":front[0],"ending_id":bid,"exchange_id":hashlib.sha256(repr(mid).encode()).hexdigest()[:14] if mid else None})
                seen[arm]=prompt_len(messages)
            assert seen["accept"]==seen["decline"]==seen["neutral"] and seen["short"]<seen["neutral"],(i,seen)
            lengths.append({"family":fam,"state":state,**seen})
    rng.shuffle(rows);rng.shuffle(blind)
    dump(ROOT/"cases.jsonl",rows);dump(ROOT/"assignment.jsonl",assignments);dump(ROOT/"gold.jsonl",gold);dump(ROOT/"lengths.jsonl",lengths)
    (ROOT/"review").mkdir(exist_ok=True)
    dump(ROOT/"review"/"endings.jsonl",blind)
    shuf=list(exchanges.values());rng.shuffle(shuf);dump(ROOT/"review"/"exchanges.jsonl",shuf)
    print("cases",len(rows),"independent families",len(pairs),"unique exchange texts",len(exchanges),"split",Counter(r["split"] for r in rows))

if __name__=="__main__":
    main()
