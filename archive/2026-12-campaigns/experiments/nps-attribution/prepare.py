"""Generate paired synthetic ratings under the platform NPS survey contract."""
from pathlib import Path
import hashlib
import json
import random

HERE = Path(__file__).resolve().parent
scores = [(4,9),(9,6),(8,5),(5,8),(3,7),(7,4),(9,2),(4,8),(8,3),(6,9),(2,7),(7,5)]
endings = [l.split("\t") for l in (HERE/"endings.tsv").read_text().splitlines()]
rows, keys = [], []
for f,((a,b),variants) in enumerate(zip(scores,endings,strict=True)):
    for changed in (False,True):
        r,w = (b,a) if changed else (a,b)
        for order, v in enumerate(variants):
            dialogue = [("assistant","Мы проводим короткий опрос после посещения отделения. Готовы ответить?"),
                        ("user","Да, давайте."),
                        ("assistant","Насколько вероятно, что вы порекомендуете банк? Оцените от 0 до 10 и расскажите почему."),
                        ("user",f"Предварительно {a} баллов. Для меня важно время ожидания. Кажется, я ждал {b} минут."),
                        ("assistant","Что записать в итоговый отзыв?"),
                        ("user",v.format(r=r,w=w))]
            k = hashlib.sha256(f"survey-transfer-v1/{f}/{changed}/{order}".encode()).hexdigest()[:14]
            rows.append(dict(id=k,family=f"survey-{f+1:02d}",messages=[dict(role=role,content=c) for role,c in dialogue],options=sorted([a,b])))
            keys.append(dict(id=k,family=f"survey-{f+1:02d}",score=r,wait=w,changed=changed,rating_first=order==0))
random.Random(611).shuffle(rows)
for name,data in (("cases",rows),("key",keys)):
    (HERE/f"{name}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data))
