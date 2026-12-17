"""Rebuild paired candidate values from official SGD dev and test dialogues."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "transfer"))
from sgd import candidates

parser=argparse.ArgumentParser()
parser.add_argument("cache",type=Path)
parser.add_argument("--out",type=Path,default=Path(__file__).with_name("cases.jsonl"))
args=parser.parse_args()
records=[]
for split in ["dev","test"]:
    pool=[]
    for shard in sorted((args.cache/split).glob("dialogues_*.json")):
        for dialogue in json.loads(shard.read_text()):
            for row in candidates(dialogue,shard.name):
                if row["gold"]!="hold" or len(row["changed"])!=1:
                    continue
                slot=row["changed"][0]
                idx=int(row["id"].split("/")[-1])
                values=[a["canonical_values"] for a in dialogue["turns"][idx]["frames"][0]["actions"] if a["slot"]==slot and a["act"]=="INFORM"]
                if len(values)!=1 or len(values[0])!=1:
                    continue
                stale=row["call"]["arguments"][slot]
                current=values[0][0]
                if not all(v and '"' not in v and len(v)<=60 for v in [stale,current]) or stale.casefold()==current.casefold():
                    continue
                pool.append({k:row[k] for k in ["id","dialogue","shard","service","history"]}|
                            {"split":split,"call":row["call"]["name"],"slot":slot,"stale":stale,"current":current})
                break
    pool.sort(key=lambda r:hashlib.sha256(("context-v1|"+split+"|"+r["id"]).encode()).hexdigest())
    records.extend(pool[:96])
args.out.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
for split in ["dev","test"]:
    part=[r for r in records if r["split"]==split]
    print(split,len(part),len(set(r["service"] for r in part)))
