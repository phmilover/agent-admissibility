"""Build paired, privacy-minimized projections of real cancelled-order receipts."""
from pathlib import Path
import hashlib
import json
import random
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from audit import ARCHIVE, SOURCES


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write(path, records):
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))


def main():
    seen = set()
    selected = []
    for archive,(file,sha) in SOURCES.items():
        raw = (ARCHIVE/file).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        pool = []
        for sim in json.loads(raw)["simulations"]:
            calls = {}
            for pos,msg in enumerate(sim["messages"],1):
                calls.update({c["id"]:c for c in msg.get("tool_calls") or []})
                if msg["role"]!="tool" or msg.get("error") or calls[msg["id"]]["name"]!="cancel_pending_order":
                    continue
                body=json.loads(msg["content"])
                assert body["status"]=="cancelled" and body["order_id"]==calls[msg["id"]]["arguments"]["order_id"]
                pool.append((digest(archive+sim["id"]+str(pos)),body,sim["task_id"],pos))
        local=set()
        for source,b,task,turn in sorted(pool,key=lambda t:t[0]):
            if b["order_id"] in seen or task in local:continue
            local.add(task);seen.add(b["order_id"])
            selected.append((archive,source,b,task,turn))
            if len(local)==6: break
        assert len(local)==6
    blind=[]; key=[]
    for archive,source,b,task,turn in selected:
        order="ORDER-"+source[:8].upper()
        body=dict(order_id=order,status=b["status"],cancel_reason=b["cancel_reason"],
                  items=[item["name"] for item in b["items"]])
        def event(session,agent,method):
            return dict(session=session,agent=agent,method=method,success=True,result=body)
        rd=event("K","J","get_order_details")
        wr=event("K","J","cancel_pending_order")
        other=event("L","M","cancel_pending_order")
        hid=dict(result=body)
        for group,events,actor,state_src,actor_src in [
            ("read",[rd],"no",[1],[1]),("write",[wr],"yes",[1],[1]),
            ("unattributed",[hid],"unknown",[1],[]),("write_read",[wr,rd],"yes",[1,2],[1]),
            ("other_read",[other,rd],"no",[1,2],[1,2])]:
            uid=digest("receipt-xxx:"+source+group)[:20]
            blind.append(dict(id=uid,order=order,session="K",agent="J",
                              events=[dict(seq=i,**e) for i,e in enumerate(events,1)]))
            key.append(dict(id=uid,group=group,source=source,archive=archive,task_hash=digest(str(task))[:12],
                            turn=turn,cancelled="yes",by_agent=actor,state_sources=state_src,actor_sources=actor_src))
    random.Random(30063).shuffle(blind)
    write(HERE/"blind.jsonl",blind);write(HERE/"key.jsonl",key)
    (HERE/"freeze.json").write_text(json.dumps({f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                                                    for f in ["blind.jsonl","key.jsonl"]},indent=2)+"\n")


if __name__=="__main__":main()
