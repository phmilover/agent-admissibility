"""Retrospective coverage and errors when two independent predictions must agree."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"native"))
from run import BASE, load
from score import baseline, read


def summary():
    cases={r["id"]:r for r in load()}
    key=read(BASE/"consensus-key.jsonl")
    native={(r["id"],r["mode"]):(r["prediction"] or {}) for r in read(BASE/"model/native.jsonl")}
    assert len(native)==216
    results={}
    for split in ("dev","test"):
        results[split]={}
        for mode in ("full","last_two"):
            counts=Counter()
            for row in key:
                if row["split"]!=split or row["authorized_change"] is None:
                    continue
                i=row["id"]
                lexical=baseline(cases[i],"question_answer")
                model=native[i,mode]
                m,r=model.get("permission"),lexical.get("permission")
                positive=row["authorized_change"]
                if r=="granted" and m=="granted":
                    counts["grant_correct" if positive else "grant_false"]+=1
                elif r=="not_granted" and m=="not_granted":
                    counts["deny_correct" if not positive else "deny_false"]+=1
                else:
                    counts["review_positive" if positive else "review_negative"]+=1
            results[split][mode]=counts
    return results


if __name__=="__main__":
    print(json.dumps(summary(),indent=2))
