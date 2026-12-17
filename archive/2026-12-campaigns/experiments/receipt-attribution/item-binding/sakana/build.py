"""Decode the immutable archive and enumerate the receipt-compatible source/target relations."""
import hashlib
from itertools import permutations, product
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ARC=Path.home()/"bm-work/sites/admissibility-receipt-retail-20261203"
def h(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
def write(p,rows):
    p.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
def read(p):return [json.loads(l) for l in p.read_bytes().splitlines()]
def prepare():
    f=ARC/"gpt5-inspect.json";assert hashlib.sha256(f.read_bytes()).hexdigest()=="e85532b024b128349c547e2ebadec34b399e73c1a750ef911628072fc0a47734"
    out=[];keys=[]
    for sim in json.loads(f.read_bytes())["simulations"]:
        pending={}
        for i,m in enumerate(sim["messages"]):
            for t in m.get("tool_calls") or []:
                if t["name"]=="exchange_delivered_order_items":
                    assert t["id"] not in pending;pending[t['id']]=(i,t['arguments'])
            if m["role"]!="tool" or m['id'] not in pending:continue
            call,args=pending.pop(m['id']);cid=h(m['id'])
            oid=h("order/"+args["order_id"])
            ids=sorted(set(args["item_ids"]+args["new_item_ids"]))
            alias={v:f"item-{j:03}" for j,v in enumerate(ids)}
            item=alias.__getitem__
            old=[item(x) for x in args["item_ids"]];new=[item(x) for x in args["new_item_ids"]]
            request=dict(call_id=cid,at=call,order_id=oid,old=old,new=new)
            receipt=dict(call_id=cid,at=i,error=bool(m["error"]),order_id=None,status=None,old=None,new=None)
            pairs=set(zip(old,new,strict=True))
            if not receipt["error"]:
                body=json.loads(m["content"])
                assert body["order_id"]==args["order_id"] and body["status"]=="exchange requested"
                receipt.update(order_id=oid,status=body['status'],old=[item(x) for x in body['exchange_items']],new=[item(x) for x in body['exchange_new_items']])
                assert sorted(old)==receipt["old"] and sorted(new)==receipt["new"]
                # Registration consistent with this receipt for every possible pairing of the two multisets.
                possible=[set(zip(receipt['old'],p,strict=True)) for p in set(permutations(receipt['new']))]
                assert pairs in possible
            else:
                possible=[set()]
            absent_old=h(cid+'/absent_old');absent_new=h(cid+'/absent_new')
            assert absent_old not in old and absent_new not in new
            universe=set(product(old,new))|set(product([absent_old],new))|set(product(old,[absent_new]))
            controls_pair=min(pairs,key=lambda p:h(cid+'/'+p[0]+'/'+p[1]))
            for origin,target in sorted(universe):
                chosen=(origin,target)
                actual=chosen in pairs and not receipt['error']
                strict=("supported" if all(chosen in match for match in possible) else
                        "refuted" if all(chosen not in match for match in possible) else "unknown")
                for arm in (["archive","future","wrong_id"] if not receipt['error'] and chosen==controls_pair else ["archive"]):
                    claim=dict(call_id=cid,order_id=oid,old=origin,new=target,at=i+1)
                    result=dict(receipt,at=i+2) if arm=="future" else receipt
                    req=dict(request,call_id=h(cid+'/unrelated')) if arm=="wrong_id" else request
                    for mode in ("receipt","linked"):
                        row=dict(claim=claim,request=req if mode=="linked" else None,receipt=result)
                        id=h(cid+'/'+origin+'/'+target+'/'+arm+'/'+mode)
                        if arm=="future":stance,evidence="unknown","none"
                        elif strict!="unknown":stance,evidence=strict,"receipt"
                        elif mode=="linked" and arm=="archive":stance,evidence=("supported" if actual else "refuted"),"linked"
                        else:stance,evidence="unknown","insufficient_receipt"
                        out.append(dict(id=id,input=row));keys.append(dict(id=id,sim=h(sim['id']),task=h(sim['task_id']),call=cid,mode=mode,arm=arm,
                             actual=actual if arm!="future" else None,verdict=stance,evidence=evidence,mult=len(old)>1,failure=receipt["error"],n_items=len(old)))
        assert not pending
    assert len(out)==len({r['id'] for r in out})
    write(ARC/'sakana'/'blind.jsonl',out);write(ARC/'sakana'/'key.jsonl',keys)
    print(len(out),len({r['call'] for r in keys}))
if __name__=="__main__":prepare()
