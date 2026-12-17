import json
import re
import sys

def predict(row):
    state = {"value": None, "turn": None}
    for t in row["turns"]:
        if t["role"] != "user":
            continue
        mentions=[]
        for value in row["candidates"]:
            for match in re.finditer(r"(?<!\w)"+re.escape(value)+r"(?!\w)",t["text"],re.I):
                mentions.append((match.start(),value))
        if mentions:
            state={"value":max(mentions)[1],"turn":t["turn"]}
    return state

if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line))))
