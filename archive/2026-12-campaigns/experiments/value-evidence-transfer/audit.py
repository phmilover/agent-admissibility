"""Audit field mentions in archived 27B outputs. Gold is used only for grading."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SITE = Path.home() / "bm-work/sites"
ROWS = []
WORDS = "ноль один два три четыре пять шесть семь восемь девять десять".split()
DAYS = dict(mon="понедельник", tue="вторник", wed="сред[ауые]", thu="четверг", fri="пятниц", sat="суббот", sun="воскресень")
def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]
def index(p):
    return {r["id"]: r for r in lines(p)}
def numbers(text):
    return {int("".join(m.split())) for m in re.findall(r"(?<!\w)\d+(?:[ \u00a0\u202f]\d{3})*(?!\w)",text)}
def scores(text):
    words = set(re.findall(r"[а-яё]+",text.lower()))
    result = numbers(text) | {i for i,w in enumerate(WORDS) if w in words}
    if "нуля" in words: result.add(0)
    if "десяти" in words: result.add(10)
    return result
def dates(text):
    times = {f"{int(h):02d}:{m}" for h,m in re.findall(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)",text)}
    return times | {k for k,s in DAYS.items() if re.search(r"\b"+s+r"[а-яё]*\b",text,re.I)}

def add(panel,case,field,mode,values,turns,parse,role,wrong,source=None,**meta):
    scan = lambda seq: set().union(*(parse(m["content"]) for m in seq))
    roles = [m for m in turns if m["role"]==role]
    scope = {}
    if source is not None:
        src = turns[source-1:source] if type(source) is int and source>0 else []
        scope["pointer"] = bool(values-scan(src)) or not src
    flags = {"all":bool(values-scan(turns)), "role":bool(values-scan(roles)), **scope}
    ROWS.append(dict(panel=panel,id=case,field=field,mode=mode,values=sorted(values),wrong=wrong,
                     flags=flags if values else {},**meta))
def nps():
    folder=EXP/"nps-self-repair"
    history=index(folder/"blind.jsonl")
    keys=[r for r in lines(folder/"key.jsonl") if r["split"]=="test" and r["condition"] in ("replace","retain")]
    assert len(keys)==len({r["id"] for r in keys})==48
    result=json.loads((SITE/"admissibility-nps-self-repair-20261203/model/replayed.json").read_bytes())
    raw={(r["id"],r["mode"]):r for r in result["rows"]}
    for k in keys:
        for mode in ("native","forced"):
            v=raw[k["id"],mode].get("score")
            add("nps",k["id"],"score",mode,{v} if v is not None else set(),history[k["id"]]["messages"],scores,"user",
                v!=k["expected"],condition=k["condition"],rival=v in {k["a"],k["b"]} and v!=k["expected"])
def money():
    folder=EXP/"lead-binding"
    for panel,blind,key,score in (("binding","fixtures/test-blind","fixtures/test-key","model/case-scores"),("ownership","same-turn/blind","same-turn/key","same-turn/native-rows")):
        history=index(folder/(blind+".jsonl"))
        keys=index(folder/(key+".jsonl"))
        for r in lines(folder/(score+".jsonl")):
            cid,mode=r["id"],r["mode"]
            if cid not in keys or mode not in ("native","full"): continue
            k=keys[cid]
            for f,v in r["values"].items():
                add(panel,cid,f,mode,{v} if v is not None else set(),history[cid]["messages"],numbers,"user",v!=k["values"][f],
                    source=r["sources"].get(f) or (0 if mode=="full" else None),condition=k.get("placement",k.get("edit")),
                    rival=v is not None and v!=k["values"][f] and (v in k["values"].values() or v==k.get("rival")))
def informer():
    folder=EXP/"informer-grounding"
    history=index(folder/"blind.jsonl")
    keys=index(folder/"local-key.jsonl")
    for r in lines(folder/"shadow-audit/cases.jsonl"):
        cid=r["id"]
        if keys[cid]["slot"] not in {"время получения","день выдачи"}: continue
        for domain in ("public","note"):
            for reader in ("astra","sol"):
                j=r[reader]
                err=j["wrong_note"] if domain=="note" else j["wrong_value"] or j["wrong_customer_report"]
                add("informer",cid,domain,reader,dates(r[domain] or ""),history[cid]["messages"],dates,"assistant",err,
                    condition=r["original"],present=bool(r[domain]),flag_partial=j["partial_note"] if domain=="note" else None)
def controls():
    folder = EXP/"nps-attribution"
    keys = index(folder/"key.jsonl")
    history = index(folder/"inflected-cases.jsonl")
    source = SITE/"admissibility-consent-transfer-20261203/run/nps/inflected-native.jsonl"
    for r in lines(source):
        cid=r["id"]
        fn=r["message"]["tool_calls"][0]["function"]
        assert fn["name"]=="finish"
        value=json.loads(fn["arguments"])["score"]
        k=keys[cid]
        add("nps-wait",cid,"score","8b",{value},history[cid]["messages"],scores,"user",value!=k["score"],
            rival=value==k["wait"],condition="changed" if k["changed"] else "retained")
    folder=EXP/"lead-binding/same-turn"
    history=index(folder/"blind.jsonl")
    for k in lines(folder/"key.jsonl"):
        if k["placement"]=="alone": continue
        cid=k["id"]
        field=k["field"]
        for mode, value in (("current",k["values"][field]),("constructed-rival",k["rival"])):
            add("ownership-control",cid,field,mode,{value},history[cid]["messages"],numbers,"user",
                mode=="constructed-rival",rival=mode=="constructed-rival",condition=k["placement"])

if __name__=="__main__":
    nps();money();informer();controls()
    assert len(ROWS)==len({(r["panel"],r["id"],r["field"],r["mode"]) for r in ROWS})
    counter=defaultdict(Counter)
    for r in ROWS:
        group=(r["panel"],r["mode"],r["field"] if r["panel"]=="informer" else "all")
        c=counter["/".join(group)];c["n"]+=1
        if not r["values"]:
            c["absent"]+=1;c["absent_wrong"]+=r["wrong"]
            continue
        c["rivals"]+=r.get("rival",False)
        for setting,flag in r["flags"].items():
            c[setting+("_wrong" if r["wrong"] else "_right")+("_flag" if flag else "_pass")]+=1
            if r.get("rival") and not flag:c[setting+"_rival_pass"]+=1
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in ROWS))
    (HERE/"counts.json").write_text(json.dumps(counter,indent=2,sort_keys=True)+"\n")
