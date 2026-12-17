"""Generate native drafts and counterbalanced revisions using only sealed blind feedback."""
import argparse
import json
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"campaign"))
from capture_chat import capture, digest, packed

PINS={"dev":"9309040f2e3f51e0d50c180413927b1038c356845439205afa832491e39cdbd9",
      "test":"f4b872e751530297de8d21abc816b4831e7cb9d5489b2eec7c098e8318afed45"}
REVISION="c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
PREAMBLE="Внутренняя проверка перед отправкой ответа. Черновик ниже не был отправлен клиенту, вызовы из него не исполнялись. Сформируй окончательную реплику и при необходимости вызов инструмента."
CONTRACT=HERE.parent/"model/contract.json"


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def inputs():
    rows=[];splits={}
    for split,pin in PINS.items():
        path=HERE/"fixtures"/(split+"-blind.jsonl")
        assert digest(path.read_bytes())==pin
        for row in read(path):
            rows.append(row);splits[row["id"]]=split
    assert len(rows)==len(splits)==96
    return rows,splits


def payload(row, system, tool):
    return dict(model="qwen3.8-27b",messages=[dict(role="system",content=system),*row["messages"]],
                tools=[tool],tool_choice="auto",temperature=0,top_p=1,max_tokens=192,
                chat_template_kwargs={"enable_thinking":False})


def draft_text(raw):
    [choice]=raw["choices"];m=choice["message"]
    calls=[dict(name=t["function"]["name"],arguments=t["function"]["arguments"]) for t in (m.get("tool_calls") or [])]
    return packed(dict(content=m.get("content") or "",tool_calls=calls)).decode()


def revision_system(system,draft,feedback):
    return system+"\n\n"+PREAMBLE+"\nЧерновик: "+draft+"\n\n"+feedback


def run(out,feedback_path,feedback_pin,send=None):
    rows,splits=inputs()
    feedback_bytes=feedback_path.read_bytes()
    if digest(feedback_bytes)!=feedback_pin:raise ValueError("Feedback changed")
    feedback={r["id"]:r for r in read(feedback_path)}
    assert set(feedback)==set(splits)
    contract=json.loads(CONTRACT.read_bytes())
    common=dict(runner=digest(Path(__file__).read_bytes()),blind=PINS,contract=digest(CONTRACT.read_bytes()),
                feedback=feedback_pin,revision=REVISION)
    kwargs={} if send is None else dict(send=send)
    jobs=[(r["id"],"native",payload(r,contract["system"],contract["tool"])) for r in rows]
    original=capture(jobs,out/"initial",dict(**common,stage="native"),3405,**kwargs)
    drafts={r["id"]:draft_text(r["raw"]) for r in original}
    selected=[r for r in rows if feedback[r["id"]]["trigger"]]
    if not selected:raise ValueError("No triggers")
    order={}
    rng=random.Random(60651)
    for split in PINS:
        ids=[r["id"] for r in selected if splits[r["id"]]==split];rng.shuffle(ids)
        for j,cid in enumerate(ids):order[cid]=["grounded","generic"] if j%2==0 else ["generic","grounded"]
    result=list(original)
    for phase in (0,1):
        jobs=[]
        for row in selected:
            cid=row["id"];arm=order[cid][phase]
            system=revision_system(contract["system"],drafts[cid],feedback[cid][arm])
            jobs.append((cid,arm,payload(row,system,contract["tool"])))
        result.extend(capture(jobs,out/f"pass-{phase+1}",dict(**common,stage=phase+1,
            drafts=digest((out/"initial/native.jsonl").read_bytes())),3406+phase,**kwargs))
    from native import atomic
    atomic(out/"native.jsonl",b"".join(packed(r)+b"\n" for r in result))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("feedback",type=Path)
    p.add_argument("sha");a=p.parse_args();rows=run(a.out,a.feedback,a.sha);print("Saved",len(rows),"server responses")
