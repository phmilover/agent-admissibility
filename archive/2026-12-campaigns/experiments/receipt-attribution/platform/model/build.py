"""Generate paired displays from recorded synthetic handler checkpoints."""
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent
def packed(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,rows): p.write_bytes(b"".join(packed(r)+b"\n" for r in rows))
def track(r):
    # state, reason, public diagnostic record; evidence is entirely synthetic
    [tool]=[a for a in json.loads((H.parent/"agent.json").read_bytes()) if a["agent"]==r["agent"] and a["args"]==r["args"]]
    events=[("agent_only","na",{"graph":tool["result"],"tool_message":r["model_tool_message"]})]
    q=r["checkpoints"][0]
    if q.get("transfer_attempted"):
        events.append(("attempted","na",{"transfer_attempted":True,"target_scheduled":q["scheduled"]}))
    if q.get("transfer_failed"):
        events.append(("failed","unspecified",{"transfer_failed":True}))
    for rpc in r["provider_events"]:
        events.append(("attempted","na",{"provider_request":rpc}))
    for observation in r.get("provider_outcomes",[]):
        if observation=={"method":"transfer_sip_participant","result":"ok"}:
            events.append(("refer_accepted","na",observation))
        elif "exception" in observation:
            reason={"603":"rejected","TimeoutError":"timeout"}.get(observation.get("sip_code") or observation["exception"],"unspecified")
            events.append(("failed",reason,observation))
    last=r["checkpoints"][-1]
    if last.get("transfer_completed"):events.append(("refer_accepted","na",{"transfer_completed":True}))
    if last.get("operator_participant_identity"):
        events.append(("bridge_joined","na",{"operator_participant_identity":"operator-session","source":"after CreateSIPParticipant(wait_until_answered=true)"}))
    if r["settled"].get("transfer_failed"):
        reason=next((v for s,v,_ in reversed(events) if s=="failed"),"unspecified")
        events.append(("failed",reason,{"transfer_failed":True,"done":r["settled"]["done"],"outcome":r["settled"]["outcome"]}))
    return events
def main():
    raw=json.loads((H/"observed.json").read_bytes());blind=[];gold=[]
    for n,r in enumerate(raw):
        events=track(r)
        trace=[dict(seq=j,observation=o) for j,(_,_,o) in enumerate(events,1)]
        for cutoff in range(len(events)+1):
            cid=sha(packed([n,cutoff]))[:16]
            for mode in ("prefix","agent","timeline"):
                if mode=="agent":
                    # A withheld future-free transport clock must not leak via absolute step.
                    visible=trace[:min(1,cutoff)];target=min(1,cutoff)
                else:
                    visible=trace[:cutoff] if mode=="prefix" else trace;target=cutoff
                state,reason=("unknown","na") if target==0 else events[target-1][:2]
                sources=[j for j,(s,_,_) in enumerate(events[:target],1) if s==state] if target else []
                blind.append(dict(id=cid,mode=mode,view=dict(cutoff=target,events=visible)))
                gold.append(dict(id=cid,mode=mode,case=n,condition=r["condition"],agent=r["agent"],cutoff=cutoff,
                                 state=state,reason=reason,sources=sources,actual="unknown" if not cutoff else events[cutoff-1][0]))
    save(H/"blind.jsonl",blind);save(H/"key.jsonl",gold)
    print(len(raw),len(blind),len(set(sha(packed(r["view"])) for r in blind)))
if __name__=="__main__":main()
