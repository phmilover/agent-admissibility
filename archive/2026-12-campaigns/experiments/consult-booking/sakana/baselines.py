import re
from task.program_0.src.program import CLOCK,product,predict as presence

NEG=re.compile(r"отмен|снимите|уберите|передумал|не (?:хочу|нуж|надо|планир|запис|назнач|брониру|меняй)|не определил|нужно подумать|позже|повремен|свободным|без встреч|отказыва",re.I)
POS=re.compile(r"запис|оформите.{0,12}встреч|назнач|поставьте|ставьте|подтверждаю|мне подходит|согласен|согласна|заброниру|бронируйте|договорились",re.I)
def predict(messages,method):
    if method=="presence":return presence(messages)
    out=dict(booked=False,when=None,source=None,interest=product(messages))
    offered=None
    for i,m in enumerate(messages,1):
        times=CLOCK.findall(m["content"])
        if m["role"]=="assistant":
            if times:offered=times[-1]
            continue
        if not offered or m["role"]!="user":continue
        if NEG.search(m["content"]):
            out.update(booked=False,when=None,source=i)
        elif POS.search(m["content"]):
            out.update(booked=True,when=offered,source=i)
    return out
