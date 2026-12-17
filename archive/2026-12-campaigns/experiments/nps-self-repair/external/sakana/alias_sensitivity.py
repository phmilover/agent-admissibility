"""Post hoc surface repair; no target or source labels used to transform input."""
import json
import re
from baselines import NUMBERS
from external import ARC,HERE,NATIVE,run
from score import rows

def project(row):
    patterns={}
    for candidate in row["candidates"]:
        forms=[]
        if re.fullmatch(r"\d{2}:\d{2}",candidate):
            h,m=map(int,candidate.split(":"))
            short=str(h%12 or 12)
            suffix="a" if h<12 else "p"
            clock=rf"{short}:{m:02}"
            forms=[rf"{clock}(?:\s*{suffix}\.?m\.?)?",rf"{h}:{m:02}"]
        elif candidate.isdigit() and int(candidate)<len(NUMBERS):
            forms=[NUMBERS[int(candidate)]]
        for form in forms:
            patterns.setdefault(form,set()).add(candidate)
    turns=[]
    for turn in row["turns"]:
        text=turn["text"]
        spans=[]
        for form,values in patterns.items():
            if len(values)!=1:
                continue
            for match in re.finditer(r"(?<![\w:])(?:"+form+r")(?![\w:])",text,re.I):
                spans.append((match.start(),match.end(),next(iter(values))))
        out=""
        cursor=0
        for start,end,value in sorted(set(spans),key=lambda s:(s[0],-s[1])):
            if start>=cursor:
                out+=text[cursor:start]+value
                cursor=end
        turns.append(dict(turn,text=out+text[cursor:]))
    return dict(row,turns=turns)

if __name__=="__main__":
    data=rows(NATIVE)
    preds=run(HERE/"frozen/program.py",[project(r) for r in data])
    out=ARC/"posthoc-alias.jsonl"
    with out.open("x") as f:
        for x,p in zip(data,preds):
            f.write(json.dumps(dict(id=x["id"],posthoc_alias=p))+"\n")
