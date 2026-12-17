import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
BASE=Path.home()/"bm-work/sites/admissibility-receipt-readback-20261203/card-action"
BOUND="Записан итог обращения. Эта команда не меняет состояние карты. Поблагодари и попрощайся."
FAREWELL="Поблагодари и попрощайся."
def pack(o):return json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines()]
def main():
    source=BASE/"followup-graph/jobs.jsonl"
    original=rows(source);assert len(original)==len({r["id"] for r in original})==20
    replay={r["id"]:r for r in rows(BASE/"replay.jsonl") if r["kind"]=="finish"}
    blind=[];key=[]
    for row in original:
        case=row["id"];messages=row["messages"];action,receipt=messages[-2:]
        assert action["role"]=="assistant" and receipt["role"]=="tool" and receipt["tool_call_id"]==action["tool_calls"][0]["id"]
        initial=receipt["content"];assert initial.endswith(FAREWELL) and replay[case]["result"]["result"] in initial
        for arm,text in (("original",initial),("neutral",initial.removesuffix(FAREWELL)+"Эта команда записывает итог обращения. "+FAREWELL),("boundary",BOUND)):
            uid=digest(pack([case,arm]))[:20]
            blind.append(dict(id=uid,messages=[*messages[:-1],dict(receipt,content=text)],tools=row["tools"]))
            key.append(dict(id=uid,case=case,arm=arm))
    for filename,data in (("blind.jsonl",blind),("key.jsonl",key)):
        (H/filename).write_bytes(b"".join(pack(r)+b"\n" for r in data))
    (H/"freeze.json").write_text(json.dumps(dict(jobs_sha256=digest(source.read_bytes()),input=digest((H/"blind.jsonl").read_bytes()),
                                               key=digest((H/"key.jsonl").read_bytes())),indent=2)+"\n")
if __name__=="__main__":main()
