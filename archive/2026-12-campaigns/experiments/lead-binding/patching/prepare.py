"""Align counterfactual Russian binding prompts at unchanged numerical token positions."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
FAMILIES=[
 ("dev","Анкета","В каких анкетах какие суммы дохода вы указали?","В новой анкете","В старой анкете","Какой доход указан в новой анкете?"),
 ("dev","Сёстры","Какие суммы зарплаты у двух сестёр?","Маша","Даша","Какова зарплата Маши?"),
 ("dev","Семья","Каков ежемесячный заработок у супругов?","У жены","У мужа","Каков ежемесячный заработок жены?"),
 ("dev","Покупка","Уточните, какие суммы нужны вам и вашему соседу на покупку.","Моя сумма","Его сумма","Сколько на покупку нужно самому клиенту?"),
 ("test","Месяц","Уточните полученную зарплату по месяцам.","В этом месяце","В том месяце","Сколько клиент получил в этом месяце?"),
 ("test","Участницы","Сколько просят взаймы две заявительницы?","Нина","Лена","Какую сумму запрашивает Нина?"),
 ("test","Владельцы","Сколько сейчас получают две сотрудницы?","У Анны","У Нины","Сколько сейчас получает Анна?"),
 ("test","Заявки","Скажите, какая сумма запрашивается по каждой заявке.","Личная заявка","Чужая заявка","Какова сумма по личной заявке клиента?"),
 ("test","Счета","Какие суммы нужны двум владелицам для покупки?","Ирина","Марина","Какая сумма нужна Ирине?"),
 ("test","Срок","Какой ежемесячный платёж записан в каждом варианте?","План А","План Б","Какой платёж записан в плане А?"),
]
SYSTEM="Определи запрошенную сумму по приведённому разговору. Ответь только одной латинской буквой A или B."


def generate(tokenizer):
    rows=[]; excluded=[]
    for i,(split,family,opening,current,other,query) in enumerate(FAMILIES):
        amounts=(str(81000+i*4000),str(142000+i*3000))
        staged=[]
        for mirror,reverse_choices in product((False,True),repeat=2):
            numbers=amounts[::-1] if mirror else amounts
            choices=numbers[::-1] if reverse_choices else numbers
            pair=[]
            for swap in (False,True):
                labels=(other,current) if swap else (current,other)
                dialogue=f"Сотрудник: {opening}\nКлиент ответил:\n{labels[0]}: {numbers[0]} рублей.\n{labels[1]}: {numbers[1]} рублей."
                user=f"{dialogue}\n{query}\nA: {choices[0]} рублей.\nB: {choices[1]} рублей."
                text=tokenizer.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=user)],
                             tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
                positions={}
                for j,number in enumerate(numbers,1):
                    end=text.index(number,text.index("Клиент ответил:"))+len(number)
                    [position]=[p for p,(left,right) in enumerate(enc.offset_mapping) if left<end<=right]
                    positions[f"num{j}"]=position
                    positions[f"next{j}"]=position+1
                correct="AB"[choices.index(numbers[int(swap)])]
                pair.append(dict(input_ids=enc.input_ids,positions=positions,correct=correct,text=user))
            a,b=pair
            if len(a["input_ids"])!=len(b["input_ids"]) or a["positions"]!=b["positions"]:
                excluded.append([family,mirror,reverse_choices]);continue
            for name,pos in a["positions"].items():
                assert a["input_ids"][pos]==b["input_ids"][pos],name
            staged.append(dict(family=family,split=split,mirror=mirror,reverse_choices=reverse_choices,
                               pair=pair))
        rows.extend(staged)
    return rows,excluded


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("tokenizer",type=Path);args=p.parse_args()
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    rows,excluded=generate(tok)
    path=HERE/"pairs.jsonl"
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    labels={x:tok.encode(x,add_special_tokens=False) for x in "AB"}
    assert all(len(v)==1 for v in labels.values())
    (HERE/"freeze.json").write_text(json.dumps(dict(labels=labels,excluded=excluded, pairs=len(rows),
             sha256=sha256(path.read_bytes()).hexdigest()),ensure_ascii=False,indent=2)+"\n")
    print("Pairs",len(rows),"excluded",excluded)
