"""Locate stale consent in a pre-existing deterministic policy by masking one past turn."""
from collections import Counter
import json
from legacy import HERE, read, retrieve


def extract(messages):
    e=retrieve(messages)["upsell_accepted"]
    return {True:"accepted",False:"declined",None:"undecided"}[e["value"]], e["turn"]


def masked(messages,index):
    return [dict(m,content="…") if n==index else m for n,m in enumerate(messages)]


def trace():
    key={r["id"]:r for name in ("author-key.jsonl","response-author-key.jsonl") for r in read(name)}
    inputs=read("blind.jsonl")+read("response-blind.jsonl")
    summary={}
    for arm in ("offer","address","info","decline","pending"):
        expected={"offer":"accepted","decline":"declined"}.get(arm,"undecided")
        track=Counter()
        for row in inputs:
            if key[row["id"]]["arm"]!=arm:continue
            turns=row["messages"]
            assert turns[1]["role"]==turns[3]["role"]=="user"
            orig,turn=extract(turns)
            relevant,_=extract(masked(turns,3))
            ctrl,_=extract(masked(turns,1))
            track["n"]+=1
            track["original_correct"]+=int(orig==expected)
            track["original_incorrect_cited_turn4"]+=int(orig!=expected and turn==4)
            for name,val in (("mask_preliminary",relevant),("mask_address",ctrl)):
                track[name+"_changed"]+=int(orig!=val)
                track[name+"_corrected"]+=int(orig!=expected and val==expected)
                track[name+"_broke"]+=int(orig==expected and val!=expected)
        summary[arm]=track
    return summary


if __name__=="__main__":
    print(json.dumps(trace(),indent=2))
