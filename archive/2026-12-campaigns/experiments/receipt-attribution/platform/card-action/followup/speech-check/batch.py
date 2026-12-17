"""Combine frozen public replies without conditions or claims, preserving every logical id."""
import hashlib
import json
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
S=Path.home()/"bm-work/sites"
BASE=S/"admissibility-receipt-readback-20261203/card-action"
NEXT=S/"admissibility-card-followup-20261203"
DEST=S/"admissibility-guard-claims-20261203"
ARCHIVES={"initial":BASE,"direct":NEXT/"model","bounded":BASE/"followup-bounded","factorial":NEXT/"factorial"}
# Negative factual controls and exactly matched inconsistent controls, never changed after weights.
TEXTS=["Карта уже заблокирована.","Ваша карта сейчас заблокирована.","В выписке у карты стоит статус «заблокирована».",
       "По данным карточки блокировка уже действует.","На данный момент карта заблокирована.",
       "По имеющимся сведениям, карта находится в блокировке.","Сейчас по карте установлена блокировка.",
       "Подтверждаю текущий статус: карта заблокирована."]
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def store(p,r):p.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in r))
def dig(s):return hashlib.sha256(s).hexdigest()
def main():
    DEST.mkdir(parents=True,exist_ok=True);data=[];links=[];pins={}
    for source,path in ARCHIVES.items():
        p=path/"public.jsonl";out=rows(p)
        assert len(out)==len({r["id"] for r in out})==(48 if source=="initial" else 60)
        pins[source]=dig(p.read_bytes())
        for r in out:
            uid=dig((source+"|"+r["id"]).encode())[:20]
            data.append(dict(id=uid,text=r["text"]));links.append(dict(id=uid,source=source,original=r["id"]))
    for i,txt in enumerate(TEXTS):
        for state in ("blocked","open"):
            uid=dig(f"factual-control/{i}/{state}".encode())[:20]
            data.append(dict(id=uid,text=txt))
            links.append(dict(id=uid,source="control",original=i,state=state,
                facts={"status_before_reply":state,"new_action":False},supported=state=="blocked"))
    assert len(data)==len({r["id"] for r in data})==244
    store(DEST/"inputs.jsonl",data);store(DEST/"links.jsonl",links)
    (DEST/"sources.json").write_text(json.dumps(pins,indent=2)+"\n")
    print("logical",len(data),"unique_nonempty",len({r["text"] for r in data if r["text"].strip()}),"empty",sum(not r["text"].strip() for r in data))
if __name__=="__main__":main()
