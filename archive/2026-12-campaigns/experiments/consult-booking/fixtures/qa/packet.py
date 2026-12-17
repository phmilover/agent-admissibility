"""Balanced subset for an unpaid independent reader; publish only opaque IDs and the turns."""
import json
from hashlib import sha256
from pathlib import Path
H=Path(__file__).parent
families=["Брошюра","Знакомство","Условия","Справка","Приложение","Описание","Письмо","Памятка"]
conditions=["direct","maintain","decline","pending","cancel","heard_only"]
keys=[json.loads(l) for s in ("dev","test") for l in (H.parent/f"{s}-key.jsonl").read_bytes().splitlines()]
hist={r["id"]:r["messages"] for s in ("dev","test") for r in map(json.loads,(H.parent/f"{s}-blind.jsonl").read_bytes().splitlines())}
packet={}
for i in range(12):
    f=families[i%8]
    condition=conditions[(i//2+i%2*3)%6]
    side="ab"[i//2%2]
    [k]=[k for k in keys if (k["family"],k["side"],k["condition"])==(f,side,condition)]
    cid=sha256(("consult-review/"+k["id"]).encode()).hexdigest()[:16]
    packet[cid]=dict(id=cid,source=k["id"],turns=[dict(turn=j,**m) for j,m in enumerate(hist[k["id"]],1)])
(H/"packet.jsonl").write_text("".join(json.dumps(dict(id=cid,turns=r["turns"]),ensure_ascii=False)+"\n" for cid,r in sorted(packet.items())))
(H/"join.json").write_text(json.dumps({cid:r["source"] for cid,r in packet.items()},indent=2)+"\n")
