"""Replay only valid native finish arguments and materialize paired policies for blind review."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model"))
from score import read, replay, node
from hashlib import sha256


def evaluate(raw,feedback_path,out):
    inputs=read(raw)
    by={(r["id"],r["mode"]):r for r in inputs}
    assert len(inputs)==len(by)
    flags={r["id"]:r["trigger"] for r in read(feedback_path)}
    assert len(flags)==96
    assert len(inputs)==len(flags)+2*sum(flags.values())
    [tool]=node().tools
    outcomes={k:replay(r["raw"],tool) for k,r in by.items()}
    packet=[];full=[];counts=Counter()
    for split in ("dev","test"):
        for b in read(HERE/"fixtures"/f"{split}-blind.jsonl"):
            cid=b["id"]
            for arm,source in (("base","native"),("generic","generic"),("quoted","grounded")):
                mode=source if flags[cid] else "native"
                v=outcomes[cid,mode];finish=v["kind"]=="finish" and "note" in v
                row=dict(id=cid,arm=arm,triggered=flags[cid],public=v.get("content",""),finish=finish,
                         reaction=v["args"].get("reaction","") if finish else None,
                         next_step=v["args"].get("next_step","") if finish else None)
                full.append(dict(**row,split=split,mode=mode,note=v.get("note"),outcome=v.get("outcome"),kind=v["kind"]))
                counts[split+"/"+arm+"/"+v["kind"]]+=1
                if split=="test":packet.append(row)
    assert len(full)==288 and len(packet)==144
    for name,value in (("review-input.jsonl",packet),("replayed.jsonl",full)):
        dest=out/name
        blob="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in value).encode()
        tmp=dest.with_suffix(".part")
        tmp.write_bytes(blob);tmp.replace(dest)
        print(name,len(value),sha256(blob).hexdigest())
    return dict(counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("feedback",type=Path)
    p.add_argument("out",type=Path);a=p.parse_args();print(evaluate(a.raw,a.feedback,a.out))
