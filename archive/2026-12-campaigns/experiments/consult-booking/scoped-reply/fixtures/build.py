"""Cross scope, affirmative onset and two offered times, preserving exact visible histories."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SCOPES = ("accept", "hearing", "material", "defer")


def packed(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main():
    with (HERE/"families.tsv").open() as f:
        families = list(csv.DictReader(f, delimiter="\t"))
    assert len({f["family"] for f in families})==4
    rows,keys=[],[]
    for f in families:
        cases={}
        for side,scope,marker in itertools.product("ab",SCOPES,(False,True)):
            before=[("assistant",f["opening"]),("user",f["preference"])]
            if f["layout"]=="extended":
                before.extend([("assistant",f["aux_question"]),("user",f["aux_answer"])])
            slot=f["time_"+side]
            before.append(("assistant",f["offer"].format(slot=slot)))
            body=f[scope]
            final=("Да, "+body) if marker else body[:1].upper()+body[1:]
            messages=[dict(role=r,content=c) for r,c in before+[("user",final)]]
            cid=hashlib.sha256(packed(messages).encode()).hexdigest()[:20]
            rows.append(dict(id=cid,messages=messages))
            keys.append(dict(id=cid, family=f["family"], side=side, scope=scope, marker=marker,
                product=f["product"], offered_time=slot, booked=scope=="accept",when=slot if scope=="accept" else None,
                offer_turn=len(messages)-1, scope_turn=len(messages),
                decision_turn=len(messages) if scope in ("accept","defer") else None))
            cases[side,scope,marker]=messages
            assert len(re.findall(r"\d{2}:\d{2}",packed(messages)))==1
        for scope in SCOPES:
            for side in "ab":
                plain,yes=(cases[side,scope,m] for m in (False,True))
                assert plain[:-1]==yes[:-1] and yes[-1]["content"]=="Да, "+plain[-1]["content"][:1].lower()+plain[-1]["content"][1:]
            for m in (False,True):
                l,r=(cases[s,scope,m] for s in "ab")
                assert [i for i in range(len(r)) if l[i]!=r[i]]==[len(r)-2]
    assert len(rows)==len({r["id"] for r in rows})==64
    lines=[]
    for name,data in (("blind",rows),("key",keys)):
        p=HERE/(name+".jsonl")
        b="".join(packed(r)+"\n" for r in sorted(data,key=lambda x:x["id"])).encode()
        p.write_bytes(b);lines.append(f"{hashlib.sha256(b).hexdigest()}  {p.name}")
    (HERE/"SHA256SUMS").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
