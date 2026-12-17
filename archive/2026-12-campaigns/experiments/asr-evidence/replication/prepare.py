"""Reconstruct local displays, and publish only opaque memberships."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from audit import checked, collect, polarity


def ident(text):
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def write(path, rows):
    path.write_text("".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in rows))


def slot(row):
    t = row["dialog"][row["turn"]]
    return tuple(sorted(s[0] for a in t["acts"] if a["act"]=="expl-conf" for s in a["slots"]))


def sign(r):
    return polarity(r["dialog"][r["turn"]]["human"])


def select(rows):
    errors=[r for r in rows if r["kind"]!="same_marker"]
    selected=list(errors)
    for pol in ("yes","no"):
        pool=[r for r in rows if r["kind"]=="same_marker" and sign(r)==pol]
        controls=[]
        for err in (r for r in errors if sign(r)==pol):
            if not pool or len(controls)>=16:
                break
            c=min(pool,key=lambda r:(slot(r)!=slot(err),r["dialog_id"]==err["dialog_id"],r["key"]))
            controls.append(c)
            pool.remove(c)
        selected.extend(controls+pool[:16-len(controls)])
    return selected


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    stage=args.archive/"replication"
    stage.mkdir(exist_ok=True)
    stats={}
    manifest=[]
    cards=[]
    inversions=[]
    for split,name,sha in [
        ("dev","dstc2_traindev","e76088617349476ed82671c91f15151a640932b7dd8f376bee96925341642d9e"),
        ("test","dstc2_test","92164700161683f7301f3cf6a0fcf8f7a7ec769a9ea7733f9ac49773c6b1c560")]:
        counts,rows=collect(checked(args.archive/(name+".tar.gz"),sha),split)
        selected=select(rows)
        stats[split]=dict(counts=counts,strata=dict(Counter(r["kind"]+"_"+sign(r) for r in rows)),selected=len(selected),
                          dialogues=len({r["dialog_id"] for r in selected}))
        for r in selected:
            i=r["turn"]
            t=r["dialog"][i]
            ids={}
            for view in ("human","asr"):
                id=ident(r["key"]+"/"+view)
                ids[view]=id
                cards.append(dict(id=id,turns=[dict(turn=2*i+1,role="system",text=t["prompt"]),
                                               dict(turn=2*i+2,role="customer",text=t[view])]))
            manifest.append(dict(split=split,dialog=r["dialog_id"],pair=r["key"],index=i,stratum=r["kind"]+"_"+sign(r),views=ids))
            if r["kind"]=="opposite":
                inversions.append(dict(split=split,pair=r["key"],sequence=r["dialog"][i:i+3]))
    write(HERE/"manifest.jsonl",manifest)
    write(stage/"blind.jsonl",sorted(cards,key=lambda r:r["id"]))
    write(stage/"recovery.jsonl",inversions)
    (HERE/"counts.json").write_text(json.dumps(stats,indent=2,sort_keys=True)+"\n")
    print(stats)
if __name__=="__main__":
    main()
