"""Reconstruct compatible item pairs using only receipt fields and prior catalog reads."""
from collections import Counter
import itertools
import json
from pathlib import Path
import sys
import hashlib
from audit import HERE, SHA, TOOL, safe_id


def candidates(body,products):
    old=body["exchange_items"]
    new=body["exchange_new_items"]
    known=dict(products)
    for it in body["items"]:
        k=it["item_id"]; v=it["product_id"]
        assert k not in known or known[k]==v
        known[k]=v
    possible=set()
    for seq in set(itertools.permutations(new)):
        pairs=tuple(sorted(zip(old,seq,strict=True)))
        if all(a not in known or b not in known or known[a]==known[b] for a,b in pairs):
            possible.add(pairs)
    return possible


def main(src):
    blob=src.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==SHA
    metrics=Counter();details=[]
    for sim in json.loads(blob)["simulations"]:
        tools={}; catalog={}
        for i,m in enumerate(sim["messages"]):
            if m["role"]=="assistant":
                for c in m.get("tool_calls") or []:tools[c["id"]]=c
            if m["role"]!="tool" or m.get("requestor")!="assistant" or m["error"]:continue
            call=tools[m["id"]]
            if call["name"]=="get_product_details":
                b=json.loads(m["content"])
                assert b["product_id"]==call["arguments"]["product_id"]
                for var in b["variants"].values():
                    k=var["item_id"];prod=b["product_id"]
                    assert k not in catalog or catalog[k]==prod
                    catalog[k]=prod
            if call["name"]!=TOOL: continue
            body=json.loads(m["content"])
            assert body["status"]=="exchange requested"
            args=call["arguments"]
            truth=tuple(sorted(zip(args["item_ids"],args["new_item_ids"],strict=True)))
            row=dict(call=safe_id(m["id"]),width=len(truth))
            for mode,knowledge in [("receipt",{}),("receipt_and_prior_catalog",catalog)]:
                allowed=candidates(body,knowledge)
                assert truth in allowed
                row[mode]=len(allowed)
                group="single" if len(truth)==1 else "multiple"
                metrics[mode+"/"+group+("/decided" if len(allowed)==1 else "/abstained")]+=1
            details.append(row)
    (HERE/"catalog-results.json").write_text(json.dumps(dict(metrics=metrics,rows=details),indent=2)+"\n")
    print(metrics)

if __name__=="__main__":
    main(Path(sys.argv[1]))
