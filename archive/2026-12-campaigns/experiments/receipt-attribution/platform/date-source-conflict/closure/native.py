"""Trace naturally proposed business writes against controlled speech decisions."""
import asyncio
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys

import probe
sys.path.insert(0,str(probe.HERE.parent))
import conditions


async def run(archive):
    sys.addaudithook(probe.trace.capture.no_network)
    directory = archive / "model"
    native = directory / "native.jsonl"
    meta = json.loads((directory / "verification.json").read_bytes())
    assert meta["fixture"] is False and meta["native_sha256"] == hashlib.sha256(native.read_bytes()).hexdigest()
    rows = {r["id"]:r for r in map(json.loads,native.read_bytes().splitlines())}
    assert len(rows)==160 and set(rows)=={r["id"] for r in conditions.cases()}
    counts = Counter()
    observations = []
    for case in conditions.cases():
        engine = case["engine"]
        mod = importlib.import_module("agent.engines."+engine)
        result = rows[case["id"]]
        assert result["status"]=="ok"
        counts[(engine,"rows")]+=1
        counts[(engine,result["route"])]+=1
        if not result["calls"]:
            continue
        flags = []
        calls = result["calls"]
        for call in calls:
            function = call["function"]
            if function["name"]!="finish":
                flags.append("other_tool")
                continue
            args=json.loads(function["arguments"])
            if engine=="reminder_predue":
                if args.get("will_pay") is True: flags.append("proposed_promise")
                if args.get("reschedule_request","").strip(): flags.append("proposed_reschedule")
            elif args.get("delivered") is True:
                flags.append("proposed_delivery")
        for flag in set(flags):counts[engine,flag]+=1
        obs = dict(id=case["id"],engine=engine,arm=case["arm"],route=result["route"],
                   text=result["text"],calls=calls,flags=flags,traces=[])
        if len(calls)==1 and calls[0]["function"]["name"]=="finish" and case["arm"]!="original":
            row=dict(id=case["id"],first_text=case["initial_bad"],text=result["text"],calls=calls)
            for verdict in ([False,True] if result["text"].strip() else [None]):
                obs["traces"].append(await probe.trace.trace(row,verdict,engine=mod,
                    state=dict(client=case["crm"],messages=case["messages"]),critic_rule=case["hint"]))
            counts[engine,"replayed_candidates"]+=1
        observations.append(obs)
    base=Path(__file__).resolve().parent
    (base/"native-traces.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in observations))
    (base/"native-counts.json").write_text(json.dumps({e:{k:n for (p,k),n in counts.items() if p==e}
        for e in conditions.ENGINES},indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    asyncio.run(run(Path(sys.argv[1])))
