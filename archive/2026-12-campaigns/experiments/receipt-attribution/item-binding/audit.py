"""Audit whether order response fields preserve item membership and pairing."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
SHA="e85532b024b128349c547e2ebadec34b399e73c1a750ef911628072fc0a47734"
TOOL="exchange_delivered_order_items"


def safe_id(s):
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def main(path):
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==SHA
    totals=Counter()
    details=[]
    for sim in json.loads(data)["simulations"]:
        pending={}
        for i,m in enumerate(sim["messages"]):
            if m["role"]=="assistant":
                for c in m.get("tool_calls") or []:
                    if c["name"]==TOOL:
                        assert c["id"] not in pending
                        pending[c["id"]]=(i,c["arguments"])
            if m["role"]!="tool" or m["id"] not in pending:continue
            call,args=pending.pop(m["id"])
            assert call<i and m["requestor"]=="assistant"
            row=dict(call=safe_id(m["id"]),sim=safe_id(sim["id"]),task=safe_id(sim["task_id"]),
                     request_turn=call,receipt_turn=i,failure=bool(m["error"]))
            totals["calls"]+=1
            if row["failure"]:
                totals["rejected"]+=1
                details.append(row)
                continue
            body=json.loads(m["content"])
            assert body["status"]=="exchange requested" and body["order_id"]==args["order_id"]
            orig=args["item_ids"];new=args["new_item_ids"]
            expected=Counter(zip(orig,new,strict=True))
            inferred=Counter(zip(body["exchange_items"],body["exchange_new_items"],strict=True))
            assert body["exchange_items"]==sorted(orig) and body["exchange_new_items"]==sorted(new)
            old_items={item["item_id"] for item in body["items"]}
            unselected=old_items-set(orig)
            assert set(orig)<=old_items
            wrong=sum((inferred-expected).values())
            n=len(orig)
            totals["recorded"]+=1
            totals["single" if n==1 else "multiple"]+=1
            totals["all_pairs"]+=n
            totals["wrong_pair_occurrences"]+=wrong
            totals["receipts_with_wrong_pairs"]+=bool(wrong)
            totals["distinct_old_item_claims"]+=len(old_items)
            totals["unsupported_old_item_claims"]+=len(unselected)
            totals["orders_with_unselected_items"]+=bool(unselected)
            # Per-call aliases preserve equalities between the lists, including repeated IDs.
            aliases={v:f"v{j+1}" for j,v in enumerate(sorted(set(orig+new)|old_items))}
            pairs=lambda a,b: [[aliases[x],aliases[y]] for x,y in zip(a,b,strict=True)]
            row.update(original_order_items=sorted(aliases[x] for x in old_items),
                       linked_call_pairs=pairs(orig,new),read_back_pairs=pairs(body["exchange_items"],body["exchange_new_items"]),
                       n=n,wrong_pairs=wrong,other_old_items=len(unselected))
            details.append(row)
        assert not pending
    assert len({r["call"] for r in details})==len(details)
    (HERE/"metrics.json").write_text(json.dumps(totals,indent=2)+"\n")
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in details))
    print(totals)
if __name__=="__main__":
    main(Path(sys.argv[1]))
