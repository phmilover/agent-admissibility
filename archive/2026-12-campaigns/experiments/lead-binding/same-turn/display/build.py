"""Generate and validate the many-to-one mapping from contrast trials to blind cards."""
import hashlib
import json
from pathlib import Path
import re
HERE=Path(__file__).resolve().parent
ARC=Path.home()/"bm-work/sites/admissibility-lead-binding-20261203/display-current-income"
QUESTIONS={"income":"Каков текущий доход самого заявителя?",
           "amount":"Какую сумму сам заявитель просит по своей текущей заявке?"}
def read(p):
    return [json.loads(l) for l in p.open()]
def pack(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def write(p,rows):
    p.write_text("".join(pack(r)+"\n" for r in rows))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    blind=HERE.parent/"blind.jsonl"; gold=HERE.parent/"key.jsonl"
    assert sha(blind)=="4bd85c6180aa7378a357b2dd27bbeb252f4e8ac2b0f95d4428348e15eb50c06a"
    assert sha(gold)=="bb6f622c4149742ed92d972ba00f0b80cc4593e0c07b6d3aecd4253def73147a"
    data={r["id"]:r["messages"] for r in read(blind)}
    cards={}; mapping=[]
    for k in read(gold):
        if k["placement"]=="alone":continue
        field=k["field"]; turn=data[k["id"]][k["sources"][field]-1]
        assert turn["role"]=="user"
        text=turn["content"]; sentences=re.split(r"(?<=[.!?])\s+",text)
        assert len(sentences)==2
        for truth,value in ((True,k["values"][field]),(False,k["rival"])):
            digits=f"{value:,}".replace(","," ")
            matched=[s for s in sentences if re.search(r"(?<!\d)"+digits+r"(?!\d)",s)]
            assert len(matched)==1
            for display,context in (("number",digits),("sentence",matched[0]),("turn",text)):
                card=dict(question=QUESTIONS[field],record=digits+" рублей",text=context)
                token=hashlib.sha256(pack(card).encode()).hexdigest()[:20]
                assert cards.setdefault(token,card)==card
                mapping.append(dict(id=k["id"],display=display,truth=truth,card=token,
                                    family=k["family"],field=field,placement=k["placement"],mirror=k["mirror"]))
    assert len(mapping)==192 and len({(r["id"],r["truth"]) for r in mapping})==64
    ARC.mkdir(exist_ok=True,parents=True)
    write(ARC/"cards.jsonl",[dict(card=k,**v) for k,v in sorted(cards.items())])
    write(ARC/"mapping.jsonl",mapping)
    print("unique",len(cards),{m:len({r["card"] for r in mapping if r["display"]==m}) for m in ("number","sentence","turn")},sha(ARC/"cards.jsonl"))
if __name__=="__main__":
    main()
