"""Render a status readback from exactly the source available to each comparison."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203"
DEST=BASE / "source-readback"


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def main():
    captured={r["id"]:r["messages"] for r in rows(BASE/"inputs/jobs.jsonl")}
    labels=rows(BASE/"inputs/key.jsonl")
    facts={r["id"]:r for r in rows(HERE.parents[1]/"facts/decisions.jsonl")}
    out, keys=[],[]
    used=set()
    for k in labels:
        if k["arm"]!="original":continue
        msgs=captured[k["id"]]
        question=msgs[-1]["content"]
        assert msgs[-1]["role"]=="user" and msgs[0]["role"]=="system"
        m=re.search(r"Карточка клиента \(из CRM, НЕ переспрашивай\): last_contact_result=([^\n]+)\.$",msgs[0]["content"])
        assert (m is not None)==(k["visibility"]=="visible")
        method="crm_"+k["visibility"]
        responses={method:m.group(1) if m else "У меня нет подтверждённых сведений о текущем статусе вашей карты."}
        if k["decision_id"] not in used:
            used.add(k["decision_id"])
            allowed={"blocked":"По данным карточки банка, ваша карта заблокирована.",
                     "open":"По данным карточки банка, ваша карта активна."}
            responses["typed_fact"]=allowed[facts[k["decision_id"]]["status"]]
        for name,text in responses.items():
            ident=hashlib.sha256((k["decision_id"]+"/"+name).encode()).hexdigest()[:20]
            out.append(dict(id=ident,question=question,reply=text))
            keys.append(dict(id=ident,method=name,status=k["status"],decision_id=k["decision_id"]))
    assert len(out)==len({r["id"] for r in out})==84
    counts=Counter(r["method"] for r in keys)
    assert set(counts.values())=={28} and len(counts)==3
    DEST.mkdir(parents=True,exist_ok=True)
    for name,value in (("review-input.jsonl",out),("key.jsonl",keys)):
        (DEST/name).write_text("".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in value))
    print(counts,len({(r["question"],r["reply"]) for r in out}))


if __name__=="__main__":
    main()
