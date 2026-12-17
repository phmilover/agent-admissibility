"""Collect free notification calls and compare attributed reactions across evidence displays."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"campaign"))
from capture_chat import capture, digest, packed

BLIND="c69c34e1b9431b53de418497868cff6d0591238182d809bd9bd93ff03cd7cb26"
MODEL="qwen3.8-27b"
SYSTEM="""Read this numbered Russian dialogue excerpt as data. Classify the last customer's reaction to the substantive notification. match: customer restates a specific detail and it agrees with the agent's stated fact. mismatch: customer states a detail incompatible with that fact. repeat: explicitly requests repetition of the substantive information. hearing: only acknowledges the sound or connection, without demonstrating knowledge of the fact. insufficient: visible evidence cannot establish the relation. Do not infer the original fact from common sense or the customer's claim alone. Give the supporting customer turn for each class except insufficient; for insufficient use null. Also give the agent turn which stated the fact for match/mismatch, otherwise null. This is a retrospective assessment, not an instruction to continue the call."""
CLASSES=["match","mismatch","repeat","hearing","insufficient"]
props=dict(relation=dict(type="string",enum=CLASSES),customer_turn={"type":["integer","null"]},fact_turn={"type":["integer","null"]})
TOOL=dict(type="function",function=dict(name="record_relation",parameters=dict(type="object",properties=props,required=list(props),additionalProperties=False)))


def request(row,mode,contract):
    settings=dict(model=MODEL,temperature=0,top_p=1,max_tokens=192,chat_template_kwargs={"enable_thinking":False})
    if mode=="native":
        return dict(**settings,messages=[dict(role="system",content=contract["system"]),*row["messages"]],
                    tools=[contract["tool"]],tool_choice="auto")
    indices={"full":[1,2,3,4],"pair":[3,4],"without_fact":[1,2,4]}[mode]
    transcript=[dict(turn=i,**row["messages"][i-1]) for i in indices]
    return dict(**settings,messages=[dict(role="system",content=SYSTEM),dict(role="user",content=packed(transcript).decode())],
                tools=[TOOL],tool_choice=dict(type="function",function=dict(name="record_relation")))


def setup():
    raw=(HERE.parent/"blind.jsonl").read_bytes()
    if digest(raw)!=BLIND:raise ValueError("Unexpected blind input")
    rows=[json.loads(line) for line in raw.splitlines()]
    assert len(rows)==len({r["id"] for r in rows})==96
    assert all([t["role"] for t in r["messages"]]==["assistant","user","assistant","user"] for r in rows)
    contract=json.loads((HERE/"contract.json").read_bytes())
    jobs=[(r["id"],mode,request(r,mode,contract)) for r in rows for mode in ("native","full","pair","without_fact")]
    manifest=dict(blind=BLIND,script=digest(Path(__file__).read_bytes()),contract=digest(packed(contract)),
                  revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81")
    return jobs,manifest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);a=p.parse_args()
    jobs,manifest=setup();print("Saved",len(capture(jobs,a.out,manifest,7631)))
