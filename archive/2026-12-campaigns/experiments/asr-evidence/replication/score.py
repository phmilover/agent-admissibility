"""Freeze independent per-view labels, then score an optional local native capture."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from model import HERE, packed
from read import MODELS


def lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def tally(gold,manifest,preds=None):
    counts=Counter()
    for r in manifest:
        refs={v:gold[id] for v,id in r["views"].items()}
        for s in [r["split"]+"/all",r["split"]+"/"+r["stratum"]]:
            counts[s+"/pairs"]+=1
            a,b=(refs[v]["state"] for v in ("human","asr"))
            counts[f"{s}/transition/{a}/{b}"]+=1
            if preds is None:
                continue
            hits=[]
            for view,id in r["views"].items():
                ref=refs[view]; pred=preds[id]
                for field in ("state","subject","question_turn","response_turn"):
                    if field in ref["disputed"]:
                        continue
                    counts[f"{s}/{view}/{field}/eligible"]+=1
                    counts[f"{s}/{view}/{field}/correct"]+=pred.get(field,"invalid")==ref[field]
                hits.append(ref["state"] is not None and pred.get("state")==ref["state"])
            if None not in (a,b):
                counts[s+"/both_eligible"]+=1
                counts[s+"/both_correct"]+=all(hits)
                if a!=b:
                    p=preds[r["views"]["asr"]].get("state")
                    counts[s+"/asr_change/eligible"]+=1
                    counts[s+"/asr_change/matched_displayed"]+=p==b
                    counts[s+"/asr_change/matched_human"]+=p==a
    return dict(sorted(counts.items()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path);p.add_argument("--native",type=Path)
    a=p.parse_args()
    manifest=lines(HERE/"manifest.jsonl")
    gold={}
    for row in lines(a.archive/"blind.jsonl"):
        key=hashlib.sha256(packed(row["turns"])).hexdigest()
        votes=[json.loads((a.archive/"readers"/f"{m}-{key}.json").read_bytes())["answer"] for m in MODELS]
        disputed=[f for f in votes[0] if votes[0][f]!=votes[1][f]]
        gold[row["id"]]={**{k:v if k not in disputed else None for k,v in votes[0].items()},
                         "disputed":disputed,"readers":votes}
    output="".join(json.dumps(dict(id=id,**g),sort_keys=True)+"\n" for id,g in sorted(gold.items())).encode()
    file=HERE/"consensus.jsonl"
    if file.exists():
        assert file.read_bytes()==output
    else:
        file.write_bytes(output)
    preds=None
    if a.native:
        preds={}
        for row in lines(a.native):
            try:
                ans=json.loads(row["raw"]["choices"][0]["message"]["content"])
                assert type(ans) is dict
            except (ValueError,TypeError,KeyError,IndexError,AssertionError):
                ans={}
            assert row["id"] not in preds
            preds[row["id"]]=ans
        assert set(preds)==set(gold)
    out=(a.archive/"native-score.json") if preds is not None else (HERE/"review-counts.json")
    out.write_text(json.dumps(tally(gold,manifest,preds),indent=2)+"\n")
if __name__=="__main__":
    main()
