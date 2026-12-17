"""Predict subsequent independent readbacks before consuming each tool result."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import importlib.util

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("readback_inputs",HERE.parent/"audit.py")
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)


def h(value):
    return sha256(str(value).encode()).hexdigest()[:18]


def audit(label, archive):
    evaluations, exposures, counts = [], [], Counter()
    for sim in archive["simulations"]:
        requests, prev, latest, pending = {}, {}, {}, {}
        context=dict(archive=label,sim=h(sim["id"]),task=sim["task_id"])
        for i,msg in enumerate(sim["messages"]):
            if msg["role"]=="assistant":
                if (msg.get("content") or "").strip():
                    for order in pending:
                        if order not in prev: continue
                        earlier,now=prev[order],latest[order]
                        exposures.append(dict(**context, order=h(order), public_index=i, read_index=earlier[0],
                                              latest_index=now[0],method=now[1],snapshot=earlier[2],latest=now[2]))
                    pending.clear()
                for call in msg.get("tool_calls") or []:
                    assert call["id"] not in requests
                    requests[call["id"]]=(call["name"],call["arguments"].get("order_id"))
            if msg["role"]!="tool" or msg.get("error"):continue
            call=requests.get(msg["id"])
            if not call or not call[1]:continue
            method,order=call
            try: body=json.loads(msg["content"])
            except (TypeError,ValueError):continue
            if not isinstance(body,dict) or body.get("order_id")!=order or not isinstance(body.get("status"),str):
                continue
            observed=body["status"]
            if method=="get_order_details":
                counts["reads"]+=1
                if order in prev:
                    a,b=prev[order],latest[order]
                    evaluations.append(dict(**context,order=h(order),index=i,previous_read=a[0],
                                            evidence_index=b[0],evidence_method=b[1],snapshot=a[2],
                                            predicted=b[2],actual=observed,intervening=b[0]!=a[0]))
                prev[order]=(i,method,observed)
                pending.pop(order,None)
            else:
                counts["mutation_returns"]+=1
                counts["mutation_after_read"]+=order in prev
                pending[order]=i
            latest[order]=(i,method,observed)
    return evaluations,exposures,counts


def main():
    reads,exposures,summary=[],[],{}
    for label,(name,pin) in source.SOURCES.items():
        data=(source.ARCHIVE/name).read_bytes();assert sha256(data).hexdigest()==pin
        rr,ee,c=audit(label,json.loads(data));reads+=rr;exposures+=ee
        for r in rr:
            c["independent_repeats"]+=1
            if r["intervening"]:
                c["read_after_operation"]+=1
                c["read_after_operation_snapshot_correct"]+=r["snapshot"]==r["actual"]
                c["read_after_operation_latest_correct"]+=r["predicted"]==r["actual"]
            c["snapshot_correct"]+=r["snapshot"]==r["actual"]
            c["latest_correct"]+=r["predicted"]==r["actual"]
            c["fix"]+=r["snapshot"]!=r["actual"] and r["predicted"]==r["actual"]
            c["regression"]+=r["snapshot"]==r["actual"] and r["predicted"]!=r["actual"]
        c["public_opportunities"]=len(ee)
        c["stale_on_public"]=sum(r["snapshot"]!=r["latest"] for r in ee)
        summary[label]=dict(c)
    for name,value in (("subsequent-reads.jsonl",reads),("speech-boundaries.jsonl",exposures)):
        (HERE/name).write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in value))
    methods=defaultdict(Counter)
    for r in reads:
        if r["intervening"]:
            c=methods[r["evidence_method"]];c["n"]+=1;c["snapshot_correct"]+=r["snapshot"]==r["actual"]
            c["latest_correct"]+=r["predicted"]==r["actual"]
    report=dict(archives=summary,intervening_methods=methods,
                opportunities_by_method=Counter(r["method"] for r in exposures if r["snapshot"]!=r["latest"]),
                stale_tasks=len({r["task"] for r in exposures if r["snapshot"]!=r["latest"]}))
    (HERE/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
