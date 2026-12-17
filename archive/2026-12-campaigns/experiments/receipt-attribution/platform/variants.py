"""Inspect pinned native regional support handlers; record whether the route predicate accepts them."""
import importlib,json
from agent_state import HERE
variants=[]
for suffix in ("ar_eg","ar_en_sa","ar_sa","en_sa","uz"):
    module=importlib.import_module("agent.engines.support_inbound_bitbank_"+suffix)
    tool=module.respond if suffix=="uz" else module.finish
    for status in ("handed_to_agent","fraud_escalated"):
        args=dict(outcome=status,**({"text":"Sintetik."} if suffix=="uz" else {"summary":"Synthetic."}))
        r=tool.invoke(dict(type="tool_call",name=tool.name,id="local",args=args)).update
        schema=module.graph.get_output_jsonschema()
        variants.append(dict(agent=suffix,tool=tool.name,outcome=r['outcome'],done=r['done'],escalate_roles=[
            k for k,v in schema["properties"].items() if v.get("x-role")=="escalate"]))
(HERE/"variants.json").write_text(json.dumps(variants,indent=2)+"\n")
