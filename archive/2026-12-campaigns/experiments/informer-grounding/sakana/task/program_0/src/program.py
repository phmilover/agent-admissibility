import sys,json,re

def predict(messages):
    turn,reply=next((i,m["content"]) for i,m in reversed(list(enumerate(messages,1))) if m["role"]=="user")
    if re.search(r"слыш|зву[кч]|связь|связи",reply,re.I):
        label="hearing"
    elif "?" in reply or re.search(r"повтор|ещ[её] раз|не уловил",reply,re.I):
        label="repeat"
    else:
        label="correct"
    return dict(type=label,turn=turn,words=None)

if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["messages"]),ensure_ascii=False))
