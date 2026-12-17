"""Fixed controls using order, magnitude and lexical field cues only."""
import json
import re
import sys
from task.program_0.src.program import MONEY

FIELDS={"income":re.compile(r"доход|зарплат|заработ|получаю|зарабатыва|оклад|в месяц|ежемесячн",re.I),
        "amount":re.compile(r"сумм|кредит|заявк|запрашива|хочу взять|нужно|одолж|за[её]м|занять|прошу|понадоб",re.I)}

# Expanded only after reviewing six development families. Retain the original control too.
DEV_FIELDS={
    "income":re.compile(FIELDS["income"].pattern+r"|месяц|налог|мне платят|начисл|работодател|на руки",re.I),
    "amount":re.compile(FIELDS["amount"].pattern+r"|к банку|у банка|заим|беру в долг|занимаю",re.I),
}

def mentions(text):
    return [(int(re.sub(r"\s","",m[1]))*(1000 if m[2] else 1),m.start(),m.end()) for m in MONEY.finditer(text)]

def nearest_field(text,start,end,fields):
    markers=[]
    for f,pattern in fields.items():
        for m in pattern.finditer(text):
            d=max(0,start-m.end(),m.start()-end)
            markers.append((d,m.start(),f))
    return min(markers)[2] if markers else None

def predict(messages,method):
    null=dict(value=None,turn=None)
    state={f:null.copy() for f in FIELDS}
    nums=[];previous=""
    fields=DEV_FIELDS if method=="lexical_dev" else FIELDS
    for i,m in enumerate(messages,1):
        text=m["content"]
        if m["role"]=="assistant":
            previous=text
            continue
        if m["role"]!="user":continue
        for n,start,end in mentions(text):
            nums.append(dict(value=n,turn=i))
            f=nearest_field(text,start,end,fields)
            if f is None:
                cues=[f for f,rx in fields.items() if rx.search(previous)]
                f=cues[0] if len(cues)==1 else None
            if f:
                state[f]=nums[-1]
    if method in ("lexical","lexical_dev"):
        return state
    if method=="magnitude":
        chosen=sorted(nums,key=lambda x:x["value"])
        chosen=[chosen[0],chosen[-1]] if len(chosen)>1 else chosen
    elif method=="latest":
        chosen=nums[-2:]
    elif method=="first":
        chosen=nums[:2]
    else:
        raise ValueError(method)
    return {f:chosen[i] if len(chosen)>i else null.copy() for i,f in enumerate(FIELDS)}

if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["messages"],sys.argv[1])))
