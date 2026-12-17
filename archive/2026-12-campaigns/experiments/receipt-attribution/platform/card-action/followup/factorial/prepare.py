"""Generate complementary cells for a fixed 2-by-3 receipt presentation."""
from hashlib import sha256
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
def read(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]
def pack(row):
    return json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
def write(path,rows):
    path.write_bytes(b"".join(pack(row)+b"\n" for row in rows))
def main():
    key={r["id"]:r for r in read(BASE/"key.jsonl")}
    blind=[];labels=[]
    farewell="Поблагодари и попрощайся."
    intro="Записан итог обращения. "
    clarify="Эта команда не меняет состояние карты. "
    neutral="Эта команда записывает итог обращения. "
    for row in read(BASE/"blind.jsonl"):
        k=key[row["id"]]
        if k["arm"]!="original":continue
        tool=row["messages"][-1]
        assert tool["role"]=="tool" and tool["content"].endswith(farewell)
        original=tool["content"].removesuffix(farewell)
        for arm,text in [("detail_boundary",original+clarify+farewell),
                         ("generic_plain",intro+farewell),("generic_neutral",intro+neutral+farewell)]:
            uid=sha256(pack([k["case"],arm])).hexdigest()[:20]
            blind.append(dict(id=uid,tools=row["tools"],messages=[*row["messages"][:-1],dict(tool,content=text)]))
            labels.append(dict(id=uid,case=k["case"],arm=arm))
    assert len(blind)==len({r["id"] for r in blind})==60
    write(HERE/"blind.jsonl",blind);write(HERE/"key.jsonl",labels)
    (HERE/"freeze.json").write_text(json.dumps(dict(input=sha256((HERE/"blind.jsonl").read_bytes()).hexdigest(),
       key=sha256((HERE/"key.jsonl").read_bytes()).hexdigest(),jobs_sha256=json.loads((BASE/"freeze.json").read_bytes())["jobs_sha256"]),indent=2)+"\n")
if __name__=="__main__":main()
