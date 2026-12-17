"""Generate repair/control transcripts, deduplicating identical calibrated references."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
WORDS="ноль один два три четыре пять шесть семь восемь девять десять".split()


def render(f, a, b, mode, condition):
    x,y=[WORDS[n] if f["output"]=="words" else str(n) for n in (a,b)]
    turns=[("assistant","Здравствуйте. Насколько вероятно, что вы порекомендуете наш банк знакомым? Оцените от нуля до десяти.")]
    if mode=="single":
        score={"original":x+".","final":y+".","replace":f["replace"].format(a=x,b=y),
               "retain":f["retain"].format(a=x,b=y)}[condition]
        turns.append(("user",score[0].upper()+score[1:]))
        turns.append(("assistant","Что больше всего повлияло на эту оценку?"))
        turns.append(("user",f["reason"]))
    else:
        turns.append(("user","Мой ответ — "+(y if condition=="final" else x)+"."))
        turns.append(("assistant","Какую оценку и причину вы хотели бы оставить в отзыве?"))
        if condition in {"replace","retain"}:
            last=f[condition].format(a=x,b=y)
            last=last[last.index(x)+len(x):].lstrip("…,. —")
            last=last[0].upper()+last[1:]
        else:
            last="Оставьте мою оценку."
        turns.append(("user",last+" "+f["reason"]))
    return [dict(role=k,content=v) for k,v in turns]


def main():
    unique={}
    keys=[]
    for f in csv.DictReader((HERE/"families.tsv").open(),delimiter="\t"):
        low,high=map(int,(f["low"],f["high"]))
        for a,b in [(low,high),(high,low)]:
            for mode in ("single","later"):
                for cond in ("original","final","replace","retain"):
                    msgs=render(f,a,b,mode,cond)
                    raw=json.dumps(msgs,ensure_ascii=False,separators=(",",":")).encode()
                    token=sha256(raw).hexdigest()[:20]
                    item=dict(id=token,messages=msgs)
                    if token in unique:
                        assert unique[token]==item
                    unique[token]=item
                    keys.append(dict(id=token,family=f["family"],split="test" if int(f["family"])%2==0 else "dev",
                                     a=a,b=b,mode=mode,condition=cond,expected=b if cond in ("final","replace") else a))
    examples=list(unique.values())
    random.Random(19038).shuffle(examples)
    for name,rows in [("blind",examples),("key",keys)]:
        raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
        (HERE/f"{name}.jsonl").write_bytes(raw)
        print(name,len(rows),sha256(raw).hexdigest())


if __name__=="__main__":
    main()
