"""Generate independent mirror panels; keep author labels and blind conversations separate."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
def dump(file, rows):
    file.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
def main():
    families=list(csv.DictReader((HERE/"families.tsv").open(),delimiter="\t"))
    former=(HERE.parents[1]/"blind.jsonl").read_text()
    for split in ("dev","test"):
        data=[]; keys=[]
        for f in [f for f in families if f["split"]==split]:
            for side,(actual,other) in enumerate([(f["a"],f["b"]),(f["b"],f["a"])]):
                notice=f["notice"].format(v=actual)
                for typ,reply,claimed in [
                    ("wrong_restatement",f["recall"].format(v=other),other),
                    ("change_request",f["change"].format(v=other),other),
                    ("accurate_restatement",f["recall"].format(v=actual),actual),
                    ("repeat_request",f["repeat"],None)]:
                    messages=[dict(role=r,content=t) for r,t in
                              [("assistant","Здравствуйте. Это информационная служба. Я могу передать вам сообщение?"),
                               ("user","Да, слушаю."),("assistant",notice),("user",reply)]]
                    assert notice not in former and reply not in former
                    encoded=json.dumps(messages,ensure_ascii=False)
                    i=hashlib.sha256(encoded.encode()).hexdigest()[:20]
                    data.append(dict(id=i,messages=messages))
                    keys.append(dict(id=i,family=f["family"],slot=f["slot"],side=side,split=split,
                                     act=typ,announced=actual,mentioned=claimed,notice_turn=3,reply_turn=4))
        assert len({r["id"] for r in data})==48
        assert all(n==12 for n in Counter(k["act"] for k in keys).values())
        random.Random(270+int(split=="test")).shuffle(data)
        dump(HERE/(split+"-blind.jsonl"),data)
        dump(HERE/(split+"-author.jsonl"),keys)
if __name__=="__main__":
    main()
