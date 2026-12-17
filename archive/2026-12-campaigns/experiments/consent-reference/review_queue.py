"""Simulate auditing categorical sales notes, preserving the original native action."""
import argparse
from collections import Counter
import json
from legacy import HERE, read, retrieve


def evaluate(archive):
    gold={r["id"]:r for n in ("author-key.jsonl","response-author-key.jsonl") for r in read(n)}
    held={r["id"] for r in json.loads((HERE/"split.json").read_text())["assignment"] if r["split"]=="test"}
    assert len(held)==40
    entries=json.loads((archive/"transfer/predictions.json").read_text())
    proposals={name:{r["id"]:r["decision"] for r in entries if r["method"]==name}
               for name in ("winner","seed")}
    assert all(v.keys()==held for v in proposals.values())
    legacy={r["id"]:{True:"accepted",False:"declined",None:"undecided"}[
                retrieve(r["messages"])["upsell_accepted"]["value"]]
            for n in ("blind.jsonl","response-blind.jsonl") for r in read(n) if r["id"] in held}
    records=[r for group in ("main","controls") for r in map(json.loads,(archive/group/"native.jsonl").open())
             if r["id"] in held]
    if len(records)!=80 or {(r["id"],r["mode"]) for r in records}!={(i,m) for i in held for m in ("direct","bounded")}:
        raise ValueError("incomplete or duplicated held-out predictions")
    result={}
    for mode in ("direct","bounded"):
        for name,est in [("sakana",proposals["winner"]),("sakana_seed",proposals["seed"]),
                         ("earlier_retriever",legacy),("retain_all",None)]:
            for subset in ("author","unanimous"):
                c=Counter()
                for r in records:
                    if r["mode"]!=mode or (subset=="unanimous" and r["id"]=="8266d99466d6bcb6"):
                        continue
                    c["episodes"]+=1
                    note=r["replay"].get("upsell_note")
                    if note not in ("declined","accepted"):
                        c["no_categorical_note"]+=1
                        continue
                    expected={"offer":"accepted","decline":"declined"}.get(gold[r["id"]]["arm"],"undecided")
                    wrong=expected!=note
                    review=est is not None and est[r["id"]]!=note
                    c["categorical_notes"]+=1
                    c["unsupported" if wrong else "supported"]+=1
                    if review:
                        c["queue"]+=1
                        c["unsupported_reviewed" if wrong else "supported_reviewed"]+=1
                    if wrong and not review:
                        c["unsupported_retained"]+=1
                eligible=min(c["unsupported"],c["supported"])>=5
                pilot=(c["unsupported_reviewed"]*2>=c["unsupported"] and
                       c["supported_reviewed"]*10<=c["supported"]) if eligible else None
                result["/".join((mode,name,subset))]=dict(counts=c,eligible=eligible,passes=pilot)
    return result


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(evaluate(p.parse_args().archive),indent=2))
