"""Incumbent: treat a time in the conversation as booking evidence."""
import json
import re
import sys
CLOCK=re.compile(r"\b(?:(?:в|во)\s+(?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье)\s+в\s+|(?:завтра|сегодня)\s+в\s+|в\s+)?(?:[01]?\d|2[0-3]):[0-5]\d\b",re.I)
PRODUCTS=[(r"брокерск","брокерский счёт"),(r"\bиис\b","ИИС"),(r"металлическ","металлический счёт"),
          (r"облигац","облигации"),(r"фонд","фонды"),(r"вклад","вклад"),(r"депозит","депозит"),
          (r"страхова","страхование"),(r"накопительн","накопительный счёт")]
def product(messages):
    for m in messages:
        for pattern,value in PRODUCTS:
            if re.search(pattern,m["content"],re.I):
                return value
    return None

def predict(messages):
    times=[m.group() for message in messages for m in CLOCK.finditer(message["content"])]
    last=next((i for i,m in reversed(list(enumerate(messages,1))) if m["role"]=="user"),None)
    return dict(booked=bool(times),when=times[-1] if times else None,source=last if times else None,interest=product(messages))

if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["messages"]),ensure_ascii=False))
