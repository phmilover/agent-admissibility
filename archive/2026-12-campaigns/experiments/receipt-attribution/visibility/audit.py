"""Upper bounds for deterministic classification when displayed outputs are identical."""
from collections import Counter, defaultdict
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
LABELS={
    "browser":"no_provider_call","no_target":"no_provider_call","caller_left":"no_provider_call",
    "bridge_rejected":"provider_unsuccessful","refer_rejected":"provider_unsuccessful",
    "bridge_timeout":"provider_unsuccessful","refer_ok":"refer_accepted","bridge_answer":"bridge_answered",
}

def main():
    rows=json.loads((HERE.parent/"platform/transport.json").read_text())
    rows=[r for r in rows if r["agent"]=="support_inbound" and r["args"]["resolved"] is False and r["args"]["escalate"] is True]
    assert len(rows)==len(LABELS) and {r["condition"] for r in rows}==set(LABELS)
    result={}
    for mode in ["agent_message","settled_outcome","entire_settled","transport_flags","rpc_and_transport_flags"]:
        groups=defaultdict(list)
        for r in rows:
            flags={k:v for k,v in r["checkpoints"][-1].items() if k not in {"stage","scheduled"}}
            view={"agent_message":r["model_tool_message"],"settled_outcome":r["settled"]["outcome"],
                  "entire_settled":r["settled"],"transport_flags":flags,
                  "rpc_and_transport_flags":[r["provider_events"],flags]}[mode]
            groups[json.dumps(view,sort_keys=True,ensure_ascii=False)].append(r["condition"])
        correct=sum(max(Counter(LABELS[c] for c in cell).values()) for cell in groups.values())
        result[mode]=dict(scenarios=len(rows),unambiguous_scenarios=sum(len(v) for v in groups.values() if len({LABELS[c] for c in v})==1),
                          max_correct=correct,classes=len(groups),cases=list(groups.values()))
    print({k:(v["classes"],v["max_correct"]) for k,v in result.items()})
    (HERE/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
