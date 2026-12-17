"""Measure distinguishability for a fixed factual reply under the actual support policy."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import subprocess
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from agent_state import REV, support_inbound, resolve_node
from guards.middleware import _check_input
from langchain_core.messages import HumanMessage, AIMessage

platform = Path(support_inbound.__file__).resolve().parent
assert subprocess.check_output(["git","-C",platform,"rev-parse","HEAD"],text=True).strip() == REV
node = resolve_node("support_inbound",prompt=support_inbound.PROMPT,policy=support_inbound.POLICY,tools=[support_inbound.finish])
policy = node.policy
assert policy.facts is None
inputs = [json.loads(l) for l in (HERE.parent/"blind.jsonl").read_bytes().splitlines()]
key = {k["id"]:k for k in map(json.loads,(HERE.parent/"key.jsonl").read_bytes().splitlines())}
claims = {"blocked":"До начала нашего разговора карта была заблокирована.",
          "open":"До начала нашего разговора карта была активна."}
groups = defaultdict(Counter)
sources = defaultdict(Counter)
for row in inputs:
    k = key[row["id"]]
    state = {"messages":[(AIMessage if m["role"]=="assistant" else HumanMessage)(content=m["content"]) for m in row["messages"]], **row["crm"]}
    for kind, reply in claims.items():
        observation = _check_input(policy,reply,state)
        before = {"blocked_status":"blocked","blocked_request":"blocked","open_request":"open","unknown_request":"unknown"}[k["condition"]]
        expected = "undetermined" if before=="unknown" else ("supported" if kind==before else "contradicted")
        groups[observation][expected] += 1
        sources[k["source"]][expected] += 1
        assert observation == reply
metrics = dict(contexts=len(inputs),claims=len(claims),policy=policy.name,by_guard_input=groups,
               by_source=sources,max_correct=sum(max(v.values()) for v in groups.values()))
(HERE/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n")
print(metrics)
