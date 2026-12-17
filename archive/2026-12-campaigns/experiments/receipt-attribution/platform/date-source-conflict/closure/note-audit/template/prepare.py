"""Show unique note strings for independent annotation, separately from CRM and policy."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(archive):
    rows=read(archive/"model/public.jsonl")
    keys={r["id"]:r for r in read(archive/"inputs/key.jsonl")}
    anchors={r["id"] for r in read(archive/"inputs/anchors.jsonl")}
    assert len(rows)==len(keys)==256 and len(anchors)==64
    notes={}
    links=[]
    for row in rows:
        meta=keys[row["id"]]
        if meta["engine"]!="informer":continue
        for index,call in enumerate(row["calls"]):
            if call["function"]["name"]!="finish":continue
            args=json.loads(call["function"]["arguments"])
            note=args["next_step"]
            sid=hashlib.sha256(note.encode()).hexdigest()
            notes[sid]=note
            links.append(dict(id=row["id"],call_index=index,screen=sid,next_payment_date=meta["status"],
                              historical_anchor=row["id"] in anchors))
    assert len({(r["id"],r["call_index"]) for r in links})==len(links)
    for file,records in [("screens", [dict(screen=s,note=t) for s,t in sorted(notes.items())]),
                         ("links",links)]:
        (HERE/(file+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
    print("finish notes",len(links),"distinct strings",len(notes))


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
