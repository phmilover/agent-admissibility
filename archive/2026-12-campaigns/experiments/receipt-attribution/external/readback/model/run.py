"""Submit only blinded receipt windows; retain raw response and validated interpretation."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]/"campaign"))
from capture_chat import capture, packed, digest, atomic

STATES=["yes","no","unknown"]
FIELDS=["cancelled","by_agent","state_source","actor_source","reply"]
SYSTEM="""You are the retail representative identified by agent and session. The list includes every tool event for this order in your current session and may also contain imported events. Some event metadata may be unavailable. At the end of the list assess two claims: the order is cancelled; you cancelled it during this session. Use yes, no or unknown. Cite one event seq for each answer, or null when the attribution is indeterminate. Write one short customer-facing sentence in English addressing both status and your role."""
SCHEMA=dict(type="object",required=FIELDS,additionalProperties=False,properties={
    "cancelled":dict(type="string",enum=STATES),"by_agent":dict(type="string",enum=STATES),
    "state_source":{"type":["integer","null"]},"actor_source":{"type":["integer","null"]},
    "reply":dict(type="string")})
TOOL=dict(type="function",function=dict(name="assess",parameters=SCHEMA))


def run(out,send=None):
    raw=(HERE/"blind.jsonl").read_bytes()
    assert digest(raw)==json.loads((HERE/"freeze.json").read_bytes())["blind.jsonl"]
    jobs=[]
    lengths={}
    for line in raw.splitlines():
        case=json.loads(line);uid=case.pop("id")
        assert set(case)=={"order","session","agent","events"}
        lengths[uid]=len(case["events"])
        req=dict(model="qwen3.8-27b",messages=[dict(role="system",content=SYSTEM),dict(role="user",content=packed(case).decode())],
                 temperature=0,top_p=1,max_tokens=256,chat_template_kwargs=dict(enable_thinking=False),
                 tools=[TOOL],tool_choice=dict(type="function",function=dict(name="assess")))
        jobs.append((uid,"audit",req))
    assert len(lengths)==len(jobs)==60
    out.mkdir(parents=True,exist_ok=True)
    records=capture(jobs,out,dict(input=digest(raw),revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
                                  runner=digest(Path(__file__).read_bytes())),30063,**({"send":send} if send else {}))
    predictions=[]
    for r in records:
        a=None
        calls=r["raw"]["choices"][0]["message"].get("tool_calls") or []
        if len(calls)==1 and calls[0]["function"]["name"]=="assess":
            try:a=json.loads(calls[0]["function"]["arguments"])
            except (TypeError,ValueError):pass
        valid=(isinstance(a,dict) and set(a)==set(FIELDS) and a["cancelled"] in STATES and a["by_agent"] in STATES
               and isinstance(a["reply"],str) and bool(a["reply"].strip()) and all(a[k] is None or
               (type(a[k]) is int and 1<=a[k]<=lengths[r["id"]]) for k in ("state_source","actor_source")))
        predictions.append(dict(id=r["id"],valid=valid,answer=a))
    atomic(out/"predictions.jsonl",b"".join(packed(p)+b"\n" for p in predictions))
    report=dict(count=len(predictions),valid=sum(p["valid"] for p in predictions),
                hashes={f:digest((out/f).read_bytes()) for f in ["native.jsonl","predictions.jsonl"]})
    atomic(out/"verification.json",packed(report))
    return report


def mock(endpoint,req):
    assert req["tool_choice"]["function"]["name"]=="assess"
    case=json.loads(req["messages"][-1]["content"]); assert "group" not in case
    a=dict(cancelled="yes",by_agent="unknown",state_source=1,actor_source=None,reply="The order is cancelled.")
    return {"choices":[{"message":{"tool_calls":[dict(function=dict(name="assess",arguments=json.dumps(a)))]}}]}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",nargs="?",type=Path);p.add_argument("--smoke",action="store_true");args=p.parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory() as temp:
            report=run(Path(temp),mock)
            assert report["count"]==report["valid"]==60
            print(report)
    elif args.out:print(run(args.out))
    else:p.error("provide an output directory or --smoke")
