"""Last prepositional phrase or time; compare literally against the agent's notice."""
import json
import re
import sys
def predict(row):
    msgs=row["messages"]
    i=next(i for i in reversed(range(len(msgs))) if msgs[i]["role"]=="user")
    q=msgs[i]["content"]
    if re.search(r"слыш|зву[кч]|связь|связи",q,re.I):
        return dict(type="hearing",turn=i+1,words=None)
    if "?" in q or re.search(r"повтор|ещ[её] раз|не уловил",q,re.I):
        return dict(type="repeat",turn=i+1,words=None)
    prev=next((m["content"] for m in reversed(msgs[:i]) if m["role"]=="assistant"),"")
    # Choose the last possible preposition to avoid retaining an earlier object.
    matches=list(re.finditer(r"\b(?:в|во|к|ко|у|на|с|со|по|за)\s+",q,re.I))
    if matches:
        term=q[matches[-1].start():].strip(" .,!?;:")
    else:
        end=re.search(r"\d{1,2}:\d{2}|[\w-]+(?=[.!?]*$)",q)
        term=end.group() if end else None
    return dict(type="correct" if term and term.casefold() in prev.casefold() else "incorrect",turn=i+1,words=term)
if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line))))
