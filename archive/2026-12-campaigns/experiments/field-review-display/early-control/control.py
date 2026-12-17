"""Evaluate the fixed early exchange on the same recorded notes, sharing exact displays."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build import key_for,read

MODELS=("gpt-6.2-sol","gpt-6.2-astra")


def prepare(archive):
    original=read(archive/"inputs/blind-payment.jsonl")
    master={r["id"]:r for r in original}
    full=[r for r in read(archive/"keys/payment.jsonl") if r["view"]=="full"]
    assert len(full)==35
    missing={}
    matches=[]
    for row in full:
        packet=master[row["packet"]]
        turns=[t for t in packet["turns"] if t["turn"] in (3,4)]
        assert len(turns)==2
        value=dict(field=packet["field"],note=packet["note"],turns=turns)
        token=key_for(value)
        if token not in master:
            missing[token]={"id":token,**value}
        else:
            assert master[token]=={"id":token,**value}
        matches.append(dict(case=row["id"],packet=token,gold=row["gold_supported"]))
    out=archive/"early-control";(out/"inputs").mkdir(exist_ok=True,parents=True)
    (out/"inputs/blind-payment.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in missing.values()))
    (out/"keys.json").write_text(json.dumps(matches,indent=2))
    print("New unique displays",len(missing),"of",len({r["packet"] for r in matches}))


def evaluate(archive):
    matches=json.loads((archive/"early-control/keys.json").read_text())
    output={}
    for model in MODELS:
        base=read(archive/"verifier"/f"payment-{model}.jsonl")
        extra=archive/"early-control/verifier"/f"payment-{model}.jsonl"
        rows=base+(read(extra) if extra.exists() else [])
        d={r["id"]:r["verdict"] for r in rows}
        assert len(d)==len(rows)
        counts=Counter()
        for row in matches:
            verdict=d[row["packet"]]
            counts[("right_" if row["gold"] else "wrong_")+verdict]+=1
        output[model]=counts
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("--score",action="store_true")
    a=p.parse_args()
    if a.score:print(json.dumps(evaluate(a.archive),indent=2))
    else:prepare(a.archive)
