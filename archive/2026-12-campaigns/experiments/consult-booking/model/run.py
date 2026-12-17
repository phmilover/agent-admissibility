"""Capture consultation actions and two readings of the same evidentiary record."""
import argparse
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"campaign"))
from capture_chat import capture, digest, packed

REVISION="c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
BLIND={"test":"31161f240f8ebba9198ff55accfa1e63dbee88bdbd0c2a6b4058cba397ef6fdf",
       "dev":"f19554451d3e9e877a6157559ca6432fcb920217d61dd1fe129095e055b128d5"}
SYSTEM=("По показанной истории установи, согласовал ли сам клиент конкретное время разговора с менеджером, "
        "и остаётся ли оно согласованным в конце. Интерес к продукту, слышимость и доступность менеджера "
        "сами по себе такого согласия не устанавливают. Состояния: agreed — действует согласие клиента; "
        "not_agreed — в доступной полной истории действующей договорённости нет; insufficient — скрытые "
        "слова не позволяют это установить. when содержит только слова про действующий день и время; иначе null. "
        "offer_turn — абсолютный номер реплики сотрудника с предложенным слотом. decision_turn — номер "
        "решающей реплики клиента: принятие, отказ, просьба отложить решение или отмена; null, если клиент "
        "не принимал решения или его слова недоступны. Нейтральная реплика не меняет согласие. "
        "Верни только вывод из показанных данных. Фактическое событие во внешнем календаре неизвестно.")
PROPS=dict(state=dict(type="string",enum=["agreed","not_agreed","insufficient"]),
           when={"type":["string","null"]},offer_turn={"type":["integer","null"]},decision_turn={"type":["integer","null"]})
TOOL={"type":"function","function":{"name":"audit_booking","parameters":{
       "type":"object","properties":PROPS,"required":list(PROPS),"additionalProperties":False}}}


def request(messages,mode,contract):
    settings=dict(model="qwen3.8-27b",temperature=0,top_p=1,max_tokens=256,
                  chat_template_kwargs={"enable_thinking":False})
    if mode=="native":
        return dict(**settings,messages=[{"role":"system","content":contract["system"]},*messages],
                    tools=[contract["tool"]],tool_choice="auto")
    view=[]
    for i,m in enumerate(messages,1):
        content=m["content"] if mode=="full" or m["role"]!="user" else "[реплика скрыта]"
        view.append(dict(turn=i,role=m["role"],content=content))
    return dict(**settings,messages=[dict(role="system",content=SYSTEM),dict(role="user",content=packed(view).decode())],
                tools=[TOOL],tool_choice=dict(type="function",function=dict(name="audit_booking")))


def setup():
    contract=json.loads((HERE/"contract.json").read_bytes());jobs={};aliases=[]
    for split,sha in BLIND.items():
        data=(HERE.parent/"fixtures"/(split+"-blind.jsonl")).read_bytes()
        if digest(data)!=sha:raise ValueError("Frozen input changed")
        for r in map(json.loads,data.splitlines()):
            for mode in ("native","full","no_client"):
                body=request(r["messages"],mode,contract)
                key=digest(packed(body));jobs[key]=(key,mode,body)
                aliases.append(dict(id=r["id"],split=split,mode=mode,key=key))
    assert len(aliases)==len({(r["id"],r["mode"]) for r in aliases})==288
    manifest=dict(revision=REVISION,inputs=BLIND,script=digest(Path(__file__).read_bytes()),
                  contract=digest(packed(contract)),aliases=digest(packed(aliases)))
    return list(jobs.values()),aliases,manifest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--dry",action="store_true")
    args=p.parse_args();jobs,aliases,manifest=setup();print("Unique requests",len(jobs),"logical",len(aliases),flush=True)
    if not args.dry:
        args.out.mkdir(exist_ok=True,parents=True);(args.out/"aliases.json").write_bytes(packed(aliases))
        capture(jobs,args.out,manifest,2415)
