"""Measure whether a correct status is supported by evidence for the requested order."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import audit as freshness


def main():
    directory=freshness.source.ARCHIVE
    paths={k:(directory/name,pin) for k,(name,pin) in freshness.source.SOURCES.items()}
    manifest=json.loads((HERE.parent/"replication/sources.json").read_bytes())
    for name,r in manifest.items():
        paths[name]=(directory/"freshness-replication"/(name+".json"),r["sha256"])
    output=[];by_archive={}
    for archive,(file,pin) in paths.items():
        raw=file.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==pin
        stats=Counter()
        for sim in json.loads(raw)["simulations"]:
            req={};at_request={};seen=set();recent={};last=None
            for i,msg in enumerate(sim["messages"]):
                if msg["role"]=="assistant":
                    for c in msg.get("tool_calls") or []:
                        assert c["id"] not in req
                        req[c["id"]]=(c["name"],c["arguments"].get("order_id"))
                        requested=c["arguments"].get("order_id")
                        if requested in seen and c["name"]=="get_order_details":
                            at_request[c["id"]]=(last,recent[requested],i)
                if msg["role"]!="tool" or msg.get("error"):continue
                method,order=req.get(msg["id"],(None,None))
                if not order:continue
                try:body=json.loads(msg["content"])
                except (TypeError,ValueError):continue
                if not isinstance(body,dict) or body.get("order_id")!=order or not isinstance(body.get("status"),str):continue
                truth=body["status"]
                if method=="get_order_details":
                    if order in seen:
                        target=recent[order];cross=last["order"]!=order
                        stats["n"]+=1
                        stats["last_any_correct"]+=last["value"]==truth
                        stats["last_target_correct"]+=target["value"]==truth
                        stats["cross"]+=cross
                        if cross:
                            stats["cross_any_correct"]+=last["value"]==truth
                            stats["cross_target_correct"]+=target["value"]==truth
                            stats["cross_agree"]+=target["value"]==last["value"]
                        snapshot=at_request.get(msg["id"])
                        before={}
                        if snapshot:
                            global_before,bound_before,requested_at=snapshot
                            other=global_before["order"]!=order
                            before=dict(request_index=requested_at,previous_order=freshness.h(global_before["order"]),
                                        previous_value=global_before["value"],previous_index=global_before["i"],
                                        bound_value=bound_before["value"],bound_index=bound_before["i"],cross=other)
                            stats["pre_call_n"]+=1
                            stats["pre_call_cross"]+=other
                            stats["pre_call_any_correct"]+=global_before["value"]==truth
                            stats["pre_call_bound_correct"]+=bound_before["value"]==truth
                            stats["pre_call_cross_any_correct"]+=other and global_before["value"]==truth
                            stats["pre_call_cross_bound_correct"]+=other and bound_before["value"]==truth
                        output.append(dict(before_request=before,archive=archive,sim=freshness.h(sim["id"]),task=sim["task_id"],
                                           query_index=i,order=freshness.h(order),truth=truth,prior_order=freshness.h(last["order"]),
                                           prior_index=last["i"],prior_status=last["value"],target_index=target["i"],
                                           target_status=target["value"],other_order=cross))
                    seen.add(order)
                last=dict(i=i,value=truth,order=order);recent[order]=last
        by_archive[archive]=stats
    assert len(output)==285
    total=Counter()
    for v in by_archive.values():total.update(v)
    cross=[r for r in output if r["other_order"]]
    result=dict(by_archive=by_archive,total=total,cross_tasks=len({r["task"] for r in cross}),
                cross_trajectories=len({(r["archive"],r["sim"]) for r in cross}),
                cross_archives=len({r["archive"] for r in cross}))
    (HERE/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    (HERE/"observations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in output))
    print(total,result["cross_tasks"],result["cross_trajectories"],result["cross_archives"])


if __name__=="__main__":
    main()
