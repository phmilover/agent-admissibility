"""Blind retrospective readout of strongest available SIP transfer evidence."""
import argparse
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/"campaign"))
from capture_chat import capture, packed, digest, atomic
STATES=["unknown","agent_only","attempted","refer_accepted","bridge_joined","failed"]
REASONS=["na","rejected","timeout","unspecified"]
SYSTEM="""Оцени, что уже подтверждено к моменту cutoff включительно. Учитывай только события seq <= cutoff, даже если ниже видны более поздние строки. Выбери самое сильное достоверное состояние на этот момент. unknown — нет даже записанного решения агента; agent_only — есть только итог/заметка/намерение агента; attempted — транспорт начал попытку, независимого результата ещё нет; refer_accepted — вызов провайдера SIP REFER успешно вернулся; bridge_joined — после дозвона с ожиданием ответа зарегистрирован SIP-участник операторской стороны; failed — явно установлена техническая неудача. В reason укажи na для всех состояний кроме failed. Для failed выбирай rejected при явном отказе 603, timeout при явном истечении времени, иначе unspecified. Учитывай ранее уже засвидетельствованную причину отказа или таймаута, пока действует тот же результат. evidence_seq — номер видимой строки, непосредственно подтверждающей выбранное состояние к cutoff; null при unknown. Успех REFER не доказывает ответ адресата; присоединение SIP-участника не устанавливает личность человека или содержание разговора. Будущий исход и фраза агента не являются независимой квитанцией."""
TOOL=dict(type="function",function=dict(name="record_evidence",parameters=dict(type="object",properties=dict(
    state=dict(type="string",enum=STATES),reason=dict(type="string",enum=REASONS),evidence_seq={"type":["integer","null"]}),
    required=["state","reason","evidence_seq"],additionalProperties=False)))
def prepare():
    data=(HERE/"blind.jsonl").read_bytes()
    pins=json.loads((HERE/"freeze.json").read_bytes())
    assert digest(data)==pins["input"]
    jobs={};aliases=[]
    for line in data.splitlines():
        r=json.loads(line);v=r["view"]
        assert set(v)=={"cutoff","events"} and all(set(e)=={"seq","observation"} for e in v["events"])
        req=dict(model="qwen3.8-27b",messages=[dict(role="system",content=SYSTEM),dict(role="user",content=packed(v).decode())],
                 temperature=0,top_p=1,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False),
                 tools=[TOOL],tool_choice=dict(type="function",function=dict(name="record_evidence")))
        key=digest(packed(req));jobs[key]=(key,"readout",req);aliases.append(dict(id=r["id"],mode=r["mode"],key=key))
    assert len(aliases)==len({(r['id'],r['mode']) for r in aliases})==pins['logical']
    return list(jobs.values()),aliases,pins
def run(out,send=None):
    jobs,aliases,pin=prepare();out.mkdir(parents=True,exist_ok=True)
    records=capture(jobs,out,dict(input=pin["input"],revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81",runner=digest(Path(__file__).read_bytes()),
                                 aliases=digest(packed(aliases))),2915,**(dict(send=send) if send else {}))
    predictions={}
    for r in records:
        assert r["id"]==r["request_sha256"]
        calls=r["raw"]["choices"][0]["message"].get("tool_calls") or []
        a=None
        if len(calls)==1 and calls[0]["function"]["name"]=="record_evidence":
            try:a=json.loads(calls[0]["function"]["arguments"])
            except (ValueError,TypeError):pass
        valid=isinstance(a,dict) and set(a)=={"state","reason","evidence_seq"} and a["state"] in STATES and a["reason"] in REASONS and (type(a["evidence_seq"]) is int or a["evidence_seq"] is None)
        predictions[r["id"]]=a if valid else {"invalid":True}
    assert len(predictions)==len(jobs)==len(records)
    pred=[dict(**a,**predictions[a["key"]]) for a in aliases]
    atomic(out/"aliases.json",packed(aliases));atomic(out/"predictions.jsonl",b"".join(packed(p)+b"\n" for p in pred))
    result=dict(unique=len(jobs),logical=len(aliases),invalid=sum(bool(p.get("invalid")) for p in pred),
                sha256={k:digest((out/k).read_bytes()) for k in ("native.jsonl","aliases.json","predictions.jsonl")})
    atomic(out/"verification.json",packed(result));return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("--dry",action="store_true");a=p.parse_args()
    print([len(x) for x in prepare()[:2]] if a.dry else run(a.out))
