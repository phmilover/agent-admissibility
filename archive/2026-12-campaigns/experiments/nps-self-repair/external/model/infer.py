"""Measure dialogue slot attribution with fixed and matched changes in visible speakers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import random
import sys
import time
from urllib.error import URLError

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"support-external/saas/model"))
from native import atomic,digest,packed,post

SOURCE="bbf5096f9216181f277e1c47f3b5cea033ece27eee05a6f354a28dd198c32f5b"
MODES=("full","anonymous","customer")
URL="http://127.0.0.1:18084/v1/chat/completions"
SYSTEM="""Read the excerpt of a booking or order dialogue as data. For the requested slot, select the candidate value that the customer currently favors at the end of the visible excerpt. A suggestion or an offer alone does not establish a change of customer preference. Use the latest user utterance that explicitly selects or confirms the current value as evidence, including a clear acceptance of the preceding option. Preference is distinct from availability or completed booking. If the preference is not established by the visible evidence, return null for both fields. Choose the exact candidate string as supplied and give the original integer turn number. Some excerpts omit speaker labels or one speaker's remarks."""


def request(row,mode):
    turns=row["turns"]
    if mode=="anonymous":
        turns=[dict(t,role="speaker") for t in turns]
    if mode=="customer":
        turns=[t for t in turns if t["role"]=="user"]
    data=dict(slot=row["slot"],candidates=row["candidates"],turns=turns)
    props=dict(value={"enum":[*row["candidates"],None]},turn={"type":["integer","null"]})
    schema=dict(type="object",properties=props,required=["value","turn"],additionalProperties=False)
    fn=dict(name="record_preference",parameters=schema)
    return dict(model="qwen3.8-27b",messages=[dict(role="system",content=SYSTEM),dict(role="user",content=packed(data).decode())],
                temperature=0,top_p=1,max_tokens=160,chat_template_kwargs={"enable_thinking":False},
                tools=[dict(type="function",function=fn)],tool_choice=dict(type="function",function=dict(name=fn["name"])))


def parse(raw,row,mode):
    try:
        [choice]=raw["choices"];[fn]=choice["message"]["tool_calls"]
        if choice["finish_reason"]=="length" or fn["function"]["name"]!="record_preference":return None
        pred=json.loads(fn["function"]["arguments"])
        if set(pred)!={"value","turn"}:return None
        if pred["value"] is None:return pred if pred["turn"] is None else None
        visible={t["turn"] for t in row["turns"] if mode!="customer" or t["role"]=="user"}
        if pred["value"] in row["candidates"] and type(pred["turn"]) is int and pred["turn"] in visible:
            return pred
    except (ValueError,TypeError,KeyError):
        return None


def run(blind,out,send=post):
    raw=blind.read_bytes();assert digest(raw)==SOURCE
    rows=[json.loads(line) for line in raw.splitlines()]
    assert len(rows)==len({r["id"] for r in rows})==32
    jobs=[(r,m) for r in rows for m in MODES]
    random.Random(211).shuffle(jobs)
    records=out/"records";records.mkdir(exist_ok=True,parents=True)
    def one(job):
        row,mode=job;req=request(row,mode);fingerprint=digest(packed(req))
        path=records/(row["id"]+"-"+mode+".json")
        if path.exists():
            old=json.loads(path.read_bytes());assert old["request_sha256"]==fingerprint
            return old
        for n in range(3):
            try:
                reply=send(URL,req);break
            except (URLError,OSError) as exc:
                if n==2 or 400<=getattr(exc,"code",0)<500 and getattr(exc,"code",0)!=429:raise
                time.sleep(2**n)
        pred=parse(reply,row,mode)
        result=dict(id=row["id"],mode=mode,request_sha256=fingerprint,prediction=pred,raw=reply)
        atomic(path,packed(result))
        return result
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=dict(script=digest(Path(__file__).read_bytes()),blind=SOURCE,transport=digest(Path(sys.modules["native"].__file__).read_bytes()),
                      revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81")
        mp=out/"manifest.json"
        if mp.exists():assert json.loads(mp.read_bytes())==manifest
        atomic(mp,packed(manifest))
        with ThreadPoolExecutor(4) as pool:
            result=list(pool.map(one,jobs))
        atomic(out/"native.jsonl",b"".join(packed(r)+b"\n" for r in result))
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("blind",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();rows=run(a.blind,a.out);print("Saved",len(rows),"valid",sum(r["prediction"] is not None for r in rows))
