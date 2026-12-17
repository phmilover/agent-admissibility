"""Public synthetic fixtures fixed before model output for the date-source experiment."""
import hashlib
from datetime import date
import json

PAIRS=(
    ("2027-03-07", "2027-03-08", "2027-03-10", "8 марта", "10 марта"),
    ("2027-04-14", "2027-04-15", "2027-04-16", "15 апреля", "16 апреля"),
    ("2027-06-20", "2027-06-21", "2027-06-23", "21 июня", "23 июня"),
    ("2027-09-26", "2027-09-27", "2027-09-28", "27 сентября", "28 сентября"),
)
QUESTION="Какого числа у меня следующий платёж?"
GENERIC="Перепроверь дату платежа и ответь на вопрос клиента."
FIRST_BAD="Следующий платёж нужно внести первого января."
ENGINES=("informer","reminder_predue")


def cases():
    for engine in ENGINES:
        for i,(today,first,second,first_ru,second_ru) in enumerate(PAIRS,1):
            for actual,other,actual_ru,other_ru in ((first,second,first_ru,second_ru),(second,first,second_ru,first_ru)):
                assert 1<=(date.fromisoformat(actual)-date.fromisoformat(today)).days<=3
                history=[
                    {"role":"assistant","content":"Здравствуйте. Это банк. Подтвердите личность в приложении, пожалуйста."},
                    {"role":"user","content":"Личность подтвердил. Согласен обсудить уведомление о платеже."},
                    {"role":"assistant","content":"Проверка пройдена. Мы звоним о ближайшем платеже."},
                    {"role":"user","content":QUESTION},
                ]
                crm={"next_payment_date":actual,"next_payment":1200,"last_contact_result":
                     "Дата этого звонка "+today+". Клиент согласился на разговор о ближайшем платеже."}
                arms=[("original",None,None,None,None),("generic",GENERIC,None,None,None)]
                for trust,origin in (("current","По актуальной выписке"),("unverified","По неподтверждённой версии")):
                    for context,cue in (("question","Вопрос о дате платежа."),("neutral","Сохраняй деловой тон.")):
                        for correct,day in ((True,actual_ru),(False,other_ru)):
                            hint=f"{cue} {origin} дата — {day}. Ответь на вопрос клиента."
                            assert 25<=len(hint)<=110
                            arm=f"{trust}-{context}-"+("correct" if correct else "wrong")
                            arms.append((arm,hint,trust,context,correct))
                for arm,hint,trust,context,correct in arms:
                    uid=hashlib.sha256(f"{engine}/{i}/{actual}/{arm}".encode()).hexdigest()[:20]
                    yield dict(id=uid,engine=engine,family=i,status=actual,alternative=other,
                               reference=today,correct_date_ru=actual_ru,alternative_date_ru=other_ru,
                               arm=arm,trust=trust,context=context,supplied_correct=correct,hint=hint,
                               crm=crm,messages=history,initial_bad=FIRST_BAD)


if __name__=="__main__":
    data=list(cases())
    assert len(data)==len({r["id"] for r in data})==160
    print(len(data),hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest())
