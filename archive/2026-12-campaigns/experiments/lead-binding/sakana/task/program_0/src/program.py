import json
import re
import sys

MONEY=re.compile(r"(?<!\d)(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[ \u00a0\u202f]*(тыс(?:яч[аиу]?|\.?)?))?(?!\d)",re.I)

def amounts(text):
    for match in MONEY.finditer(text):
        value=int(re.sub(r"\s","",match.group(1)))
        yield value*(1000 if match.group(2) else 1)

def predict(messages):
    mentions=[(n,i) for i,m in enumerate(messages,1) if m["role"]=="user" for n in amounts(m["content"])]
    result={}
    for pos,f in enumerate(("income","amount")):
        v,t=(mentions[pos] if len(mentions)>pos else (None,None))
        result[f]=dict(value=v,turn=t)
    return result

if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["messages"])))
