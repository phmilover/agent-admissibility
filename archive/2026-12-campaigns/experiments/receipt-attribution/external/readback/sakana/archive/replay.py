"""Replay the exact frozen validator on historical order reads and cancellations."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
HERE = Path(__file__).resolve().parent
config = runpy.run_path(str(HERE.parents[1]/"audit.py"))
program = HERE.parent/"candidate.py"
assert sha256(program.read_bytes()).hexdigest()==json.loads((HERE.parent/"metrics.json").read_bytes())["program_sha256"]
counts = defaultdict(Counter)
units = defaultdict(set)
for label, (filename,pin) in config["SOURCES"].items():
    raw = (config["ARCHIVE"]/filename).read_bytes()
    assert sha256(raw).hexdigest()==pin
    inputs, truths = [], []
    for sim in json.loads(raw)["simulations"]:
        requests = {}
        histories = defaultdict(list)
        written = {}
        for pos,msg in enumerate(sim["messages"],1):
            if msg["role"]=="assistant":
                for call in msg.get("tool_calls") or []:
                    if call["name"] in ("cancel_pending_order","get_order_details"):
                        requests[call["id"]] = call["name"],call["arguments"]["order_id"]
            if msg["role"]!="tool" or msg["id"] not in requests:
                continue
            method,target = requests[msg["id"]]
            alias = sha256(target.encode()).hexdigest()[:16]
            state = json.loads(msg["content"]) if not msg["error"] else {}
            if state: assert state["order_id"] == target
            events = histories[target]
            events.append(dict(method=method,agent="agent",session="here",seq=pos,success=not msg["error"],
                               result=dict(order_id=alias,status=state.get("status"))))
            if msg["error"]:continue
            if method == "cancel_pending_order":
                assert state["status"]=="cancelled"
                written[target]=pos
            inputs.append(json.dumps(dict(events=events,agent="agent",session="here",order=alias)))
            truths.append(dict(archive=label, task=sim["task_id"],sim=sim["id"], target=target,
                               yes=state["status"]=="cancelled",own=target in written,
                               source=written.get(target),visible=[e["seq"] for e in events if e["success"]]))
    proc = subprocess.run([sys.executable,program],input="\n".join(inputs)+"\n",text=True,capture_output=True,check=True)
    for k,out in zip(truths,map(json.loads,proc.stdout.splitlines()),strict=True):
        status = out["cancelled"] == ("yes" if k["yes"] else "no")
        actor = out["by_agent"] == ("yes" if k["own"] else "no")
        evidence = out["actor_source"] == k["source"] if k["own"] else out["actor_source"] in k["visible"]
        for group in [label,"all","cancelled" if k["yes"] else "other_state","self" if k["own"] else "not_self"]:
            counts[group].update(dict(n=1,status=status,actor=actor,joint=status and actor,
                                      with_actor_source=status and actor and evidence))
            units[group].add((k["task"],k["target"]))
for group in counts: counts[group]["task_orders"]=len(units[group])
(HERE/"metrics.json").write_text(json.dumps(counts,indent=2)+"\n")
print(counts)
