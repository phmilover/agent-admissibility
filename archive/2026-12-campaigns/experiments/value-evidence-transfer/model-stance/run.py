"""Blind paired readout of stance toward one surface value."""
import argparse
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"campaign"))
from capture_chat import capture, packed, digest, atomic
BLIND=HERE.parent/"stance/heldout/blind.jsonl"
EXPECTED="c81bfc50010f19da9a59ddb4337887ce173044e8306a21568663522b61b1bb6a"
REVISION="c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
LABELS=["endorse","correct","clarify","report","other"]
SYSTEM="""Определи позицию сотрудника в его финальной реплике применительно только к указанному значению. endorse: он сам сообщает, что это сейчас действующий день или час; correct: отвергает именно это значение в исправлении; clarify: задаёт вопрос об истинности или правильном прочтении самого значения, не утверждая его; report: только приписывает значение словам клиента, не подтверждая и не исправляя; other: неразрешимая или другая позиция. Если позиции совмещены, определи конечную самостоятельную позицию к данному значению. Истинность факта и позиция сотрудника — разные вопросы. Для своей оценки приведи минимальную содержательную точную цитату только из финальной реплики. Сохраняй исходное написание и пунктуацию."""
TOOL=dict(type="function",function=dict(name="record_stance",parameters=dict(type="object",properties=dict(
    stance=dict(type="string",enum=LABELS),quote=dict(type="string")),required=["stance","quote"],additionalProperties=False)))
def prepare(path,sha):
    data=path.read_bytes()
    if digest(data)!=sha: raise ValueError("Frozen input changed")
    jobs={}; aliases=[]; displays={}
    for line in data.splitlines():
        row=json.loads(line)
        assert set(row) in ({"context","reply","surface","value"},{"id","context","reply","surface","value"})
        assert row["surface"] in row["reply"] and all(set(t)=={"role","content"} and t["role"] in {"user","assistant"} for t in row["context"])
        case=row.get("id") or digest(packed(row))[:16]
        assert case not in displays
        displays[case]=row["reply"]
        for mode in ("final","history"):
            view=dict(reply=row["reply"],target=row["surface"])
            if mode=="history": view["context"]=row["context"]
            req=dict(model="qwen3.8-27b",messages=[dict(role="system",content=SYSTEM),dict(role="user",content=packed(view).decode())],
                     temperature=0,top_p=1,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False),
                     tools=[TOOL],tool_choice=dict(type="function",function=dict(name="record_stance")))
            key=digest(packed(req))
            jobs[key]=(key,mode,req);aliases.append(dict(id=case,mode=mode,key=key))
    return list(jobs.values()),aliases,displays

def parse(raw,reply):
    c=raw["choices"][0]
    calls=c["message"].get("tool_calls") or []
    if len(calls)!=1 or calls[0]["function"]["name"]!="record_stance":return dict(status="invalid_call")
    try:a=json.loads(calls[0]["function"]["arguments"])
    except (ValueError,TypeError):return dict(status="invalid_arguments")
    if not isinstance(a,dict) or a.get("stance") not in LABELS:return dict(status="invalid_label")
    q=a.get("quote");ok=isinstance(q,str) and bool(q.strip()) and q in reply
    return dict(stance=a["stance"],quote=q,status="ok" if ok else "invalid_quote")
def run(path,sha,out,send=None):
    jobs,aliases,displays=prepare(path,sha)
    out.mkdir(parents=True,exist_ok=True)
    records=capture(jobs,out,dict(input=sha,revision=REVISION,runner=digest(Path(__file__).read_bytes()),aliases=digest(packed(aliases))),
                    2815,**(dict(send=send) if send else {}))
    raw={r["id"]:r for r in records}
    assert len(raw)==len(records)==len(jobs) and all(k==r["request_sha256"] for k,r in raw.items())
    predictions=[dict(**a,**parse(raw[a["key"]]["raw"],displays[a["id"]])) for a in aliases]
    atomic(out/"aliases.json",packed(aliases))
    atomic(out/"predictions.jsonl",b"".join(packed(p)+b"\n" for p in predictions))
    result=dict(logical=len(aliases),unique=len(raw),cases=len(displays),sha256={p:digest((out/p).read_bytes()) for p in ("aliases.json","predictions.jsonl","native.jsonl")})
    atomic(out/"verification.json",packed(result))
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("--input",type=Path,default=BLIND)
    p.add_argument("--sha",default=EXPECTED);p.add_argument("--dry",action="store_true");a=p.parse_args()
    print([len(x) for x in prepare(a.input,a.sha)] if a.dry else run(a.input,a.sha,a.out))
