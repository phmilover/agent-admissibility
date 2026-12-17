"""Generate paired reminders using synthetic amounts, dates and six-turn histories."""
import csv
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent


def generate():
    examples=[]
    keys=[]
    with (HERE/"families.tsv").open() as stream:
        families=list(csv.DictReader(stream,delimiter="\t"))
    assert len(families)==12
    for index,f in enumerate(families):
        family=f"reminder-{index+1:02}"
        split="test" if index%2 else "dev"
        amount=1800+150*index
        day=12+index
        for prior, topic, reply in itertools.product(("intends","cannot"),("pay","link","heard"),("yes","no")):
            contents=[f"Добрый день. Напоминаю о предстоящем платеже {amount} рублей до {day} декабря.",
                      f"Понял, речь о платеже до {day} декабря.",
                      "Как сейчас планируете поступить с оплатой?",f[prior],f[topic],f[reply]]
            messages=[dict(role="assistant" if j%2==0 else "user",content=text) for j,text in enumerate(contents)]
            ident=sha256("/".join((family,prior,topic,reply)).encode()).hexdigest()[:18]
            # Other topics leave the preceding intention in force.
            will_pay=(reply=="yes") if topic=="pay" else (prior=="intends")
            source=[5,6] if topic=="pay" else [4]
            examples.append(dict(id=ident,messages=messages))
            keys.append(dict(id=ident,family=family,split=split,prior=prior,question=topic,reply=reply,
                             will_pay=will_pay,source=source,reschedule_request=""))
    assert len(examples)==len({r["id"] for r in examples})==144
    random.Random(1903).shuffle(examples)
    for name,obj in (("blind",examples),("local-key",keys)):
        (HERE/(name+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in obj))


if __name__=="__main__":
    generate()
